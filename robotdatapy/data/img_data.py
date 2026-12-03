import numpy as np
import os
from rosbags.highlevel import AnyReader
from pathlib import Path
from dataclasses import dataclass
import matplotlib.pyplot as plt
import concurrent
import rvl
import struct

from robotdatapy.bag_reader import iter_raw_messages
from robotdatapy.data.robot_data import RobotData
import cv2
import pykitti
from robotdatapy.camera import CameraParams
from robotdatapy.exceptions import MsgNotFound
from rosbags.image import message_to_cvimage

class ImgData(RobotData):
    """
    Class for easy access to image data over time
    """
    
    def __init__(
            self, 
            times, 
            imgs,
            data_type,
            data_path=None,
            time_tol=.1, 
            causal=False, 
            t0=None, 
            time_range=None,
            compressed=True,
            color_space=None,
            compressed_rvl=False
        ): 
        """
        Class for easy access to image data over time

        Args:
            times (np.array, shape=(n,)): times of images
            imgs (list, shape=(n,)): list of images or image messages
            data_type (str): type of data file: 'bag', 'kitti', 'raw'
            data_path (str): path to data file
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If 
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from 
                the data_path. Defaults to None.
            time_range (list, shape=(2,), optional): Two element list indicating range of times
                (before being offset with t0) that should be stored within object
            compressed (bool, optional): True if data_path contains compressed images
        """        
        super().__init__(time_tol=time_tol, interp=False, causal=causal)

        if time_range is not None:
            assert time_range[0] < time_range[1], "time_range must be given in incrementing order"
            start_idx = np.where(np.array(times) >= time_range[0])[0][0]
            end_idx = np.where(np.array(times) <= time_range[1])[0][-1]
            times = times[start_idx:end_idx+1]
            imgs = imgs[start_idx:end_idx+1]
        
        self.set_times(times)
        self.imgs = imgs
        
        data_path = os.path.expanduser(os.path.expandvars(data_path)) if data_path is not None else None
        self.compressed = compressed
        self.color_space = color_space
        self.compressed_rvl = compressed_rvl
        self.data_path = data_path
        self.data_type = data_type
        self.interp = False
        if t0 is not None:
            self.set_t0(t0)
            
        self.camera_params = CameraParams()
            
    @classmethod
    def from_dict(cls, img_data_dict):
        """
        Create an ImgData object as specified by a dictionary of kwargs.

        Args:
            img_data_dict (dict): Dictionary with key 'type' and other kwargs
                depending on the type. Type can be 'bag', 'kitti', 'zip', or 'npz'.

        Raises:
            ValueError: ValueError if invalid type

        Returns:
            ImgData: ImgData object.
        """
        if img_data_dict['type'] == 'bag':
            return cls.from_bag(**{k: v for k, v in img_data_dict.items() if k != 'type'})
        elif img_data_dict['type'] == 'kitti':
            return cls.from_kitti(**{k: v for k, v in img_data_dict.items() if k != 'type'})
        elif img_data_dict['type'] == 'zip':
            return cls.from_zip(**{k: v for k, v in img_data_dict.items() if k != 'type'})
        elif img_data_dict['type'] == 'npz':
            return cls.from_npz(**{k: v for k, v in img_data_dict.items() if k != 'type'})
        else:
            raise ValueError(f"Invalid img data type: {img_data_dict['type']}")
            
    @classmethod
    def from_bag(cls, path, topic, camera_info_topic=None, time_range=None, time_range_relative=False,
                 time_tol=.1, causal=False, t0=None, compressed=True, color_space=None,
                 compressed_rvl=False, stride=1, ignore_ros_time=False, ros_distro=None,
                 times=None, times_window=.5):
        """
        Creates ImgData object from bag file

        Args:
            path (str): ROS bag file path
            topic (str): ROS image topic
            camera_info_topic (str, optional): ROS camera info topic used to extract camera
                parameters if provided. Defaults to None.
            time_range (list, shape=(2,), optional): Two element list indicating range of times
                that should be stored within object
            time_range_relative (bool, optional): If True, time_range is interpreted as relative
                to the bag start time. Defaults to False.
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from
                the data_path. Defaults to None.
            compressed (bool, optional): True if data_path contains compressed images
            stride (int, optional): Keep every nth frame. stride=1 keeps all frames, stride=3
                keeps every 3rd frame. Useful for reducing memory usage. Defaults to 1.
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            times (list, optional): Header times [s] of the images to load. For each, the image
                with the closest header stamp within time_tol is kept (requested times with no
                image that close are skipped, and an image closest to several requested times is
                kept once). Only messages recorded within times_window of each requested time
                are read, so a few images can be loaded quickly from a large bag. Cannot be
                combined with time_range, stride or ignore_ros_time. Defaults to None.
            times_window (float, optional): Half-width [s] of the bag recording-time window
                searched around each of times; must cover the delay between header stamps and
                recording times. Defaults to .5.
        """
        if times is not None:
            assert time_range is None and stride == 1 and not ignore_ros_time, \
                "times cannot be combined with time_range, stride or ignore_ros_time"
            img_data = cls(
                *cls._msgs_near_times(path, topic, times, time_tol, times_window, ros_distro),
                data_type='bag', data_path=path, time_tol=time_tol, causal=causal, t0=t0,
                compressed=compressed, color_space=color_space, compressed_rvl=compressed_rvl)
            if camera_info_topic is not None:
                img_data.extract_params(camera_info_topic)
            return img_data

        if time_range is not None:
            assert time_range[0] < time_range[1], "time_range must be given in incrementing order"

        # Convert relative time_range to absolute if needed
        if time_range is not None and time_range_relative:
            time_range = cls.get_absolute_bag_time(path, np.array(time_range)).tolist()

        # Convert time_range from seconds to nanoseconds for rosbags
        if time_range is not None and not ignore_ros_time:
            start_ns = int(time_range[0] * 1e9)
            stop_ns = int(time_range[1] * 1e9)
        else:
            start_ns = None
            stop_ns = None

        typestore = cls.distro_to_typestore(ros_distro)

        times = []
        img_msgs = []
        with AnyReader([Path(path)], default_typestore=typestore) as reader:
            connections = [x for x in reader.connections if x.topic == topic]
            if len(connections) == 0:
                raise MsgNotFound(topic, path)
            for frame_idx, (connection, timestamp, rawdata) in enumerate(iter_raw_messages(
                reader, connections, start=start_ns, stop=stop_ns
            )):
                if connection.topic != topic:
                    continue
                if frame_idx % stride:
                    continue
                msg = reader.deserialize(rawdata, connection.msgtype)
                t = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
                if (
                    ignore_ros_time and time_range is not None 
                    and (t < time_range[0] or t > time_range[1])
                ):
                    continue

                times.append(t)
                img_msgs.append(msg)
        
        img_msgs = [msg for _, msg in sorted(zip(times, img_msgs), key=lambda zipped: zipped[0])]
        times = sorted(times)

        img_data = cls(times=times, imgs=img_msgs, data_type='bag',  data_path=path, 
                   time_tol=time_tol, causal=causal, t0=t0, compressed=compressed, 
                   color_space=color_space, compressed_rvl=compressed_rvl)
        if camera_info_topic is not None:
            img_data.extract_params(camera_info_topic)
        return img_data

    @classmethod
    def _msgs_near_times(cls, path, topic, times, time_tol, times_window, ros_distro):
        """
        (sorted header times, messages) of the images closest to each requested time, reading
        only messages recorded within times_window of each requested time.
        """
        typestore = cls.distro_to_typestore(ros_distro)
        found = {}
        with AnyReader([Path(path)], default_typestore=typestore) as reader:
            connections = [x for x in reader.connections if x.topic == topic]
            if len(connections) == 0:
                raise MsgNotFound(topic, path)
            for t in np.unique(np.asarray(times, dtype=float)):
                best = None
                for connection, _, rawdata in iter_raw_messages(
                    reader, connections, start=int((t - times_window) * 1e9),
                    stop=int((t + times_window) * 1e9)
                ):
                    msg = reader.deserialize(rawdata, connection.msgtype)
                    stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
                    dt = abs(stamp[0] + stamp[1] * 1e-9 - t)
                    if dt <= time_tol and (best is None or dt < best[0]):
                        best = (dt, stamp, msg)
                if best is not None:
                    found[best[1]] = best[2]
        stamps = sorted(found)
        return [sec + nanosec * 1e-9 for sec, nanosec in stamps], [found[s] for s in stamps]

    @classmethod
    def from_kitti(cls, path, kitti_type, kitti_sequence='00', time_range=None, time_tol=.1, causal=False, 
                 t0=None, compressed=True, color_space='passthrough', compressed_rvl=False):
        """
        Creates ImgData object from bag file

        Args:
            path (str): Path to directory that contains KITTI data.
            kitti_sequence (str): The KITTI sequence to use.
            kitti_type (str): 'rgb' or 'depth'
            time_range (list, shape=(2,), optional): Two element list indicating range of times
                that should be stored within object
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If 
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from 
                the data_path. Defaults to None.
            time_range (list, shape=(2,), optional): Two element list indicating range of times
                (before being offset with t0) that should be stored within object
            compressed (bool, optional): True if data_path contains compressed images
        """
        assert kitti_type == 'rgb' or kitti_type == 'depth'
        data_file = os.path.expanduser(os.path.expandvars(path))

        if kitti_type == 'rgb':
            dataset = pykitti.odometry(data_file, kitti_sequence)
            times = np.asarray([d.total_seconds() for d in dataset.timestamps])
        elif kitti_type == 'depth':
            dataset = pykitti.odometry(data_file, kitti_sequence)
            times = np.asarray([d.total_seconds() for d in dataset.timestamps])

        img_data = cls(times=times, imgs=dataset, data_type='kitti',  data_path=path,
                       time_tol=time_tol, causal=causal, t0=t0, compressed=compressed, 
                       color_space=color_space, compressed_rvl=compressed_rvl)
        img_data.kitti_type = kitti_type
        img_data.kitti_depth_img_path = data_file + '/sequences/' + kitti_sequence  + '/depth/'
        return img_data
    
    @classmethod
    def from_zip(cls, path, **kwargs):
        """
        Load image data from zip file
        """
        times = []
        imgs = []
        directory_path = path.replace('.zip', '')
        directory_path = os.path.expanduser(os.path.expandvars(directory_path))
        
        os.system(f"cd {os.path.dirname(path)} && unzip {path}")
        with open(os.path.join(directory_path, 'metadata.txt'), 'r') as f:
            for line in f:
                idx, secs, nsecs = line.strip().split()
                times.append(float(secs) + float(nsecs) * 1e-9)
                imgs.append(cv2.imread(os.path.join(directory_path, f"{idx}.png")))
        os.system(f"rm -r {directory_path}")
        return cls(times=times, imgs=imgs, data_type='raw', **kwargs)
    
    @classmethod
    def from_npz(cls, path, **kwargs):
        """
        Load image data from npz file
        """
        data = np.load(path)
        times = data['times']
        imgs = data['imgs']
        return cls(times=times, imgs=imgs, data_type='raw', **kwargs)
        
    def to_mp4(self, path, fps=30, colormap=None, norm_range=None):
        """
        Save image data to mp4 file

        Args:
            path (str): File path to save mp4 file
            fps (int, optional): frames per second. Defaults to 30.
            colormap (int, optional): cv2 colormap constant (e.g. cv2.COLORMAP_JET).
                If set, each frame is normalized to 8-bit and colormapped — required
                for single-channel/depth streams. Defaults to None.
            norm_range (tuple, optional): (min, max) bounds for colormap normalization,
                in the source image's native units. If None, each frame is normalized
                independently with cv2.NORM_MINMAX. Defaults to None.
        """
        def prep(img):
            if colormap is not None:
                if norm_range is not None:
                    lo, hi = norm_range
                    img8 = np.clip((img.astype(np.float32) - lo) * (255.0 / (hi - lo)),
                                   0, 255).astype(np.uint8)
                else:
                    img8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                return cv2.applyColorMap(img8, colormap)
            if len(img.shape) > 2:
                return img[:,:,:3]
            return img

        sample_img = prep(self.img(self.t0))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(path, fourcc, fps, (sample_img.shape[1], sample_img.shape[0]))
        for t in self.times:
            out.write(prep(self.img(t)))
        out.release()
        return

    def to_zip(self, path):
        """
        Save image data to zip file
        """
        directory_path = path.replace('.zip', '')
        os.makedirs(os.path.expanduser(os.path.expandvars(directory_path)), exist_ok=False)
        with open(os.path.join(directory_path, 'metadata.txt'), 'w') as f:
            for i, t in enumerate(self.times):
                f.write(f"{i} {int(t)} {int((t % 1) * 1e9)}\n")
        for i, t in enumerate(self.times):
            cv2.imwrite(os.path.join(directory_path, f"{i}.png"), self.img(t))
        # TODO: speedup?
        # write_img = lambda i: cv2.imwrite(os.path.join(directory_path, f"{i}.png"), self.img(self.times[i]))
        # executor = concurrent.futures.ProcessPoolExecutor(10)
        # futures = [executor.submit(write_img, i) for i in range(len(self.times))]
        # concurrent.futures.wait(futures)

        prev_dir = os.getcwd()
        os.chdir(os.path.dirname(directory_path))
        os.system(f"zip -r {os.path.basename(path)} {os.path.basename(directory_path)}")
        os.system(f"rm -r {os.path.basename(directory_path)}")
        os.chdir(prev_dir)
        
    def to_npz(self, path):
        """
        Save image data to npz file
        """
        imgs = []
        for i in range(len(self.times)):
            imgs.append(self._load_img(i))
        np.savez(path, times=np.array(self.times), imgs=np.array(imgs))
        return
        
    
    def extract_params(self, topic=None):
        """
        Get camera parameters

        Args:
            topic (str): ROS topic name containing cameraInfo msg

        Returns:
            np.array, shape=(3,3): camera intrinsic matrix K
        """
        if self.data_type == 'bag' or self.data_type == 'bag2':
            self.camera_params = CameraParams.from_bag(self.data_path, topic)
        elif self.data_type == 'kitti':
            P2 = self.imgs.calib.P_rect_20.reshape((3, 4))
            k, r, t, _, _, _, _ = cv2.decomposeProjectionMatrix(P2)
            self.camera_params = CameraParams(k, np.zeros(4), 1241, 376) # Hard coding for now.... TODO: improve this
        else:
            assert False, "data_type not supported, please choose from: bag, bag2, kitti"
        return self.camera_params.K, self.camera_params.D
        
    def img(self, t: float):
        """
        Image at time t.

        Args:
            t (float): time

        Returns:
            cv image
        """
        idx = self.idx(t)
        return self._load_img(idx)
    
    def show(self, t, ax=None):
        """
        Show image at time t.

        Args:
            t (float): time
        """
        img = self.img(t)
        if ax is None:
            _, ax = plt.subplots()
        if len(img.shape) == 3:
            ax.imshow(img[...,::-1])
        else:
            ax.imshow(img)
        ax.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False, labelbottom=False, labelleft=False)
        return ax
    
    def clip(self, t0: float, tf: float):
        """
        Clips image data from between t0 and tf

        Args:
            t0 (float): start clip time
            tf (float): end clip time
        """
        idx0 = self.idx(t0, force_single=True)
        idxf = self.idx(tf, force_single=True)
        self.set_times(self.times[idx0:idxf+1])
        self.imgs = self.imgs[idx0:idxf+1]
        return
    
    def img_header(self, t: float):
        """
        Returns image header at time t (if data_type is 'bag')

        Args:
            t (float): time

        Returns:
            ROS header
        """
        assert self.data_type == 'bag' or self.data_type == 'bag2', "must be from a rosbag to have message header"
        idx = self.idx(t)
        return self.imgs[idx].header
        
    
    def _load_img(self, idx: int):
        """
        Loads image at index idx
        
        Args:
            idx (int): index of image
        
        Returns:
            cv image
        """
        if self.data_type == 'bag' or self.data_type == 'bag2':
            if not self.compressed:
                img = message_to_cvimage(self.imgs[idx], color_space=self.color_space)
            elif self.compressed_rvl:
                assert self.width is not None and self.height is not None
                npix = self.width * self.height
                payload = struct.pack('<I', npix) + bytes(self.imgs[idx].data[20:])
                decompressed = rvl.decompress(payload)
                img = np.frombuffer(decompressed, dtype=np.uint16).reshape(
                    (self.height, self.width))
            else:
                img = message_to_cvimage(self.imgs[idx], color_space=self.color_space)
                
        elif self.data_type == 'kitti' and self.kitti_type == 'rgb':
            pil_image = self.imgs.get_cam2(idx)
            img = np.array(pil_image)
            # Convert RGB to BGR
            img = img[:, :, ::-1].copy()

        elif self.data_type == 'kitti' and self.kitti_type == 'depth':
            # img = np.load(self.data_file + '/sequences/' + self.kitti_sequence  + '/depth/' + str(idx).zfill(6) + '.npy')
            img = np.load(self.kitti_depth_img_path + str(idx).zfill(6) + '.npy')
        
        elif self.data_type == 'raw':
            img = self.imgs[idx]
            
        else:
            raise ValueError("data_type not supported, please choose from: raw, bag, kitti")
            
        return img

    @property
    def K(self):
        return self.camera_params.K
    
    @property
    def D(self):
        return self.camera_params.D
    
    @property
    def width(self):
        return self.camera_params.width
    
    @property
    def height(self):
        return self.camera_params.height
    
    @property
    def T(self):
        return self.camera_params.T
