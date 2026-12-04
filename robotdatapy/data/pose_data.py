###########################################################
#
# pose_data.py
#
# Interface for robot pose data. Currently supports data
# from ROS bags, CSV files, and KITTI datasets.
#
# Authors: Mason Peterson, Lucas Jia
#
# December 21, 2024
#
###########################################################


import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp
import pandas as pd
import os
from datetime import timezone
from rosbags.highlevel import AnyReader
from pathlib import Path
import matplotlib.pyplot as plt
import pykitti
import utm
import cv2
import evo
import csv
import yaml
from typing import List, Tuple

from robotdatapy.bag_reader import iter_raw_messages
from robotdatapy.data.robot_data import RobotData

DEFAULT_GT_OPTIONS = {
    'cols': {
        'time': ["#timestamp_kf"],
        'position': ['x', 'y', 'z'],
        # Header names in file order (columns 4-7 are qw, qx, qy, qz)
        'orientation': ["qw", "qx", "qy", "qz"],
    },
    'col_nums': {
        'time': [0],
        'position': [1, 2, 3],
        # Column indices read as (qx, qy, qz, qw)
        'orientation': [5, 6, 7, 4]
    },
    'timescale': 1e-9
}
KIMERA_MULTI_GT_CSV_OPTIONS = DEFAULT_GT_OPTIONS


# margin (seconds) around a time range when reading dynamic tf messages
TF_TIME_RANGE_MARGIN_S = 1.0


def tf_topics(tf_topic_namespace: str = None) -> Tuple[str, str]:
    """
    The (tf, tf_static) topics: /tf and /tf_static, or /<namespace>/tf and
    /<namespace>/tf_static (e.g., for a robot-namespaced TF tree).

    Args:
        tf_topic_namespace (str, optional): namespace of the TF topics. Defaults to None.

    Returns:
        Tuple[str, str]: tf topic, tf_static topic
    """
    prefix = f"/{tf_topic_namespace.strip('/')}" if tf_topic_namespace else ""
    return f"{prefix}/tf", f"{prefix}/tf_static"


KITTI_ODOM_TO_RAW = {
    '00': ('2011_10_03', '0027', 0, 4540),
    '01': ('2011_10_03', '0042', 0, 1100),
    '02': ('2011_10_03', '0034', 0, 4660),
    '03': ('2011_09_26', '0067', 0, 800),
    '04': ('2011_09_30', '0016', 0, 270),
    '05': ('2011_09_30', '0018', 0, 2760),
    '06': ('2011_09_30', '0020', 0, 1100),
    '07': ('2011_09_30', '0027', 0, 1100),
    '08': ('2011_09_30', '0028', 1100, 5170),
    '09': ('2011_09_30', '0033', 0, 1590),
    '10': ('2011_09_30', '0034', 0, 1200),
}

class PoseData(RobotData):
    """
    Class for easy access to object poses over time
    """

    def __init__(
        self,
        times,
        positions,
        orientations,
        interp=True,
        causal=False,
        time_tol=.1,
        t0=None,
        T_premultiply=None,
        T_postmultiply=None,
        time_range: Tuple[float, float] = None
    ):
        """
        Class for easy access to object poses over time

        Args:
            times (np.array, shape(n,)): times of the poses
            positions (np.array, shape(n,3)): xyz positions of the poses
            orientations (np.array, shape(n,4)): quaternions of the poses
            interp (bool): interpolate between closest times, else choose the closest time.
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from
                the data_file. Defaults to None.
            T_premultiply (np.array, shape(4,4)): Rigid transform to premultiply to the pose.
            T_postmultiply (np.array, shape(4,4)): Rigid transform to postmultiply to the pose.
        """
        super().__init__(time_tol=time_tol, interp=interp, causal=causal)
        
        if time_range is not None:
            if time_range[0] is not None:
                start_idx = np.where(np.array(times) >= time_range[0])[0][0]
            else:
                start_idx = 0
            if time_range[1] is not None:
                end_idx = np.where(np.array(times) <= time_range[1])[0][-1]
            else:
                end_idx = len(times) - 1
            times = times[start_idx:end_idx+1]
            positions = positions[start_idx:end_idx+1]
            orientations = orientations[start_idx:end_idx+1]
        
        self.set_times(np.array(times))
        self.positions = np.array(positions)
        self.orientations = np.array(orientations)
        self.untransformed_poses = np.tile(np.eye(4), (len(self.times), 1, 1))
        self.untransformed_poses[:, :3, :3] = Rot.from_quat(self.orientations).as_matrix()
        self.untransformed_poses[:, :3, 3] = self.positions
        if t0 is not None:
            self.set_t0(t0)
        self.T_premultiply = T_premultiply
        self.T_postmultiply = T_postmultiply

    @classmethod
    def from_dict(cls, pose_data_dict):
        """
        Create a PoseData object as specified by a dictionary of kwargs.

        Args:
            pose_data_dict (dict): Dictionary with key 'type' and other kwargs
                depending on the type. Type can be 'bag', 'bag_tf', 'csv', or 'kitti'.

        Raises:
            ValueError: ValueError if invalid type

        Returns:
            PoseData: PoseData object.
        """
        if pose_data_dict['type'] == 'bag':
            return cls.from_bag(**{k: v for k, v in pose_data_dict.items() if k != 'type'})
        elif pose_data_dict['type'] == 'bag_tf':
            return cls.from_bag_tf(**{k: v for k, v in pose_data_dict.items() if k != 'type'})
        elif pose_data_dict['type'] == 'csv':
            return cls.from_csv(**{k: v for k, v in pose_data_dict.items() if k != 'type'})
        elif pose_data_dict['type'] == 'kitti':
            return cls.from_kitti(**{k: v for k, v in pose_data_dict.items() if k != 'type'})
        elif pose_data_dict['type'] == 'kitti_raw':
            return cls.from_kitti_raw(**{k: v for k, v in pose_data_dict.items() if k != 'type'})
        else:
            raise ValueError("Invalid pose data type")

    @classmethod
    def from_yaml(cls, yaml_path):
        """
        Create a PoseData object as specified by a dictionary of kwargs contained in
        a yaml file (see from_dict).

        Args:
            pose_data_dict (dict): Dictionary with key 'type' and other kwargs
                depending on the type. Type can be 'bag', 'csv', 'kitti', or 'bag_tf.

        Raises:
            ValueError: ValueError if invalid type

        Returns:
            PoseData: PoseData object.
        """
        with open(os.path.expanduser(yaml_path), 'r') as f:
            args = yaml.safe_load(f)
        return cls.from_dict(args)

    @classmethod
    def from_csv(cls, path, csv_options=DEFAULT_GT_OPTIONS, interp=True, causal=False, time_tol=.1,
                 t0=None, T_premultiply=None, T_postmultiply=None, time_range=None, time_range_relative=False):
        """
        Extracts pose data from csv file with 9 columns for time (sec/nanosec), position, and orientation

        Args:
            path (str): CSV file path
            csv_options (dict): Can include dict of structure: dict['col'], dict['col_nums'] which
                map to dicts containing keys of 'time', 'position', and 'orientation' and the
                corresponding column names and numbers. csv_options['timescale'] can be given if
                the time column is not in seconds.
            interp (bool): interpolate between closest times, else choose the closest time.
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from
                the data_file. Defaults to None.
            T_premultiply (np.array, shape(4,4)): Rigid transform to premultiply to the pose.
            T_postmultiply (np.array, shape(4,4)): Rigid transform to postmultiply to the pose.
            time_range (list, optional): Time range to filter the poses. Defaults to None.
            time_range_relative (bool, optional): Whether the time range is relative to t0. Defaults to False.
        """
        path = os.path.expanduser(os.path.expandvars(path))
        if csv_options is None:
            pose_df = pd.read_csv(path, usecols=['header.stamp.secs', 'header.stamp.nsecs', 'pose.position.x', 'pose.position.y', 'pose.position.z',
                'pose.orientation.x', 'pose.orientation.y', 'pose.orientation.z', 'pose.orientation.w'])
            positions = pd.DataFrame.to_numpy(pose_df.iloc[:, 2:5])
            orientations = pd.DataFrame.to_numpy(pose_df.iloc[:, 5:9])
            times = (pd.DataFrame.to_numpy(pose_df.iloc[:,0:1]) + pd.DataFrame.to_numpy(pose_df.iloc[:,1:2])*1e-9).reshape(-1)
        else:
            cols = csv_options['cols']
            pose_df = pd.read_csv(path, usecols=cols['time'] + cols['position'] + cols['orientation'])

            if 'col_nums' in csv_options:
                t_cn = csv_options['col_nums']['time']
                pos_cn = csv_options['col_nums']['position']
                ori_cn = csv_options['col_nums']['orientation']
            else:
                t_cn, pos_cn, ori_cn = [0], [1,2,3], [4,5,6,7]
            positions = pd.DataFrame.to_numpy(pose_df.iloc[:, pos_cn])
            orientations = pd.DataFrame.to_numpy(pose_df.iloc[:, ori_cn])
            times = pd.DataFrame.to_numpy(pose_df.iloc[:,t_cn]).astype(np.float64).reshape(-1)

        if 'timescale' in csv_options:
            times *= csv_options['timescale']
            
        if time_range is not None:
            if time_range_relative:
                time_range = [times[0] + time_range[0], times[0] + time_range[1]]
            time_mask = (times >= time_range[0]) & (times <= time_range[1])
            times = times[time_mask]
            positions = positions[time_mask]
            orientations = orientations[time_mask]

        return cls(times, positions, orientations, interp=interp, causal=causal, time_tol=time_tol,
                   t0=t0, T_premultiply=T_premultiply, T_postmultiply=T_postmultiply)

    @classmethod
    def from_kmd_gt_csv(cls, path, **kwargs):
        """
        Extracts pose data from a Kimera-Multi Data ground truth csv file.
        The csv file should have columns
        '#timestamp_kf', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz'.

        Args:
            path (str): CSV file path
            kwargs: Additional arguments to pass to from_csv
        """
        csv_options = KIMERA_MULTI_GT_CSV_OPTIONS
        return cls.from_csv(path, csv_options, **kwargs)

    @classmethod
    def from_bag(
        cls,
        path: str,
        topic: str,
        interp: bool = True,
        causal: bool = False,
        time_tol: float = .1,
        t0: float = None,
        T_premultiply: np.array = None,
        T_postmultiply: np.array = None,
        time_range: list = None,
        time_range_relative: bool = False,
        ignore_ros_time: bool = False,
        ros_distro: str = None
    ):
        """
        Create a PoseData object from a ROS bag file. Supports msg types PoseStamped and Odometry.

        Args:
            path (str): ROS bag file path
            topic (str): ROS pose topic
            interp (bool): interpolate between closest times, else choose the closest time.
            causal (bool): if True, only use data that is available at the time requested.
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from
                the data_file. Defaults to None.
            T_premultiply (np.array, shape(4,4)): Rigid transform to premultiply to the pose.
            T_postmultiply (np.array, shape(4,4)): Rigid transform to postmultiply to the pose.
            time_range (list, shape=(2,), optional): Two element list indicating range of times
                that should be stored within object.
            time_range_relative (bool, optional): If True, time_range is interpreted as relative
                to the bag start time. Defaults to False.
            ignore_ros_time (bool, optional): If True, filter by header timestamps rather than
                bag recording timestamps. Use for datasets where header time and bag recording
                time differ significantly. Defaults to False.
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.

        Returns:
            PoseData: PoseData object
        """
        path = os.path.expanduser(os.path.expandvars(path))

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
        positions = []
        orientations = []
        with AnyReader([Path(path)], default_typestore=typestore) as reader:
            connections = [x for x in reader.connections if x.topic == topic]
            if len(connections) == 0:
                assert False, f"topic {topic} not found in bag file {path}"

            last_path_msg = None
            t0 = None
            for (connection, timestamp, rawdata) in iter_raw_messages(
                reader, connections, start=start_ns, stop=stop_ns
            ):
                msg = reader.deserialize(rawdata, connection.msgtype)
                t_msg = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
                if ignore_ros_time and time_range is not None and (t_msg < time_range[0] or t_msg > time_range[1]):
                    continue
                if t0 is None:
                    t0 = t_msg
                if type(msg).__name__ == 'geometry_msgs__msg__PoseStamped':
                    pose = msg.pose
                elif type(msg).__name__ == 'nav_msgs__msg__Odometry':
                    pose = msg.pose.pose
                elif type(msg).__name__ == 'nav_msgs__msg__Path':
                    last_path_msg = msg
                    # if msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9 - t0 > 800:
                    #     break
                    continue
                else:
                    assert False, "invalid msg type (not PoseStamped or Odometry)"
                times.append(msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9)
                positions.append([pose.position.x, pose.position.y, pose.position.z])
                orientations.append([pose.orientation.x, pose.orientation.y,
                                     pose.orientation.z, pose.orientation.w])

            if last_path_msg is not None:
                for pose_stamped in last_path_msg.poses:
                    times.append(pose_stamped.header.stamp.sec + pose_stamped.header.stamp.nanosec*1e-9)
                    positions.append([pose_stamped.pose.position.x,
                                      pose_stamped.pose.position.y, pose_stamped.pose.position.z])
                    orientations.append([pose_stamped.pose.orientation.x, pose_stamped.pose.orientation.y,
                                         pose_stamped.pose.orientation.z, pose_stamped.pose.orientation.w])

        return cls(times, positions, orientations, interp=interp, causal=causal, time_tol=time_tol,
                   t0=t0, T_premultiply=T_premultiply, T_postmultiply=T_postmultiply)

    @classmethod
    def from_bag_tf(
        cls, path: str, parent_frame: str, child_frame: str, time_range=None,
        time_range_relative=False, ros_distro=None, tf_topic_namespace=None, **kwargs
    ):
        """
        Create a PoseData object from a ROS bag file using tf (/tf, /tf_static topic) messages.

        Args:
            path (str): ROS bag file path
            parent_frame (str): parent frame
            child_frame (str): child frame
            kwargs: Additional arguments to pass to from_bag
            time_range (list, shape=(2,), optional): Two element list indicating range of times
                that should be stored within object.
            time_range_relative (bool, optional): If True, time_range is interpreted as relative
                to the bag start time. Defaults to False.
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            tf_topic_namespace (str, optional): Read /<tf_topic_namespace>/tf and
                /<tf_topic_namespace>/tf_static instead of /tf and /tf_static. Defaults to None.

        Returns:
            PoseData: PoseData object
        """
        # Convert relative time_range to absolute if needed
        if time_range is not None and time_range_relative:
            time_range = cls.get_absolute_bag_time(path, np.array(time_range)).tolist()

        tf_tree = cls._tf_tree_from_bag(path, ros_distro=ros_distro, tf_topic_namespace=tf_topic_namespace)
        frame_chain = [child_frame]
        tf_types = []
        T_parent_child = []


        while frame_chain[-1] != parent_frame:
            if frame_chain[-1] not in tf_tree:
                assert False, f"parent_frame {parent_frame} not found in bag file {path}"
            new_parent = frame_chain[-1]
            frame_chain.append(tf_tree[new_parent][1])
            tf_types.append(tf_tree[new_parent][0])

        frame_chain = frame_chain[::-1]
        tf_types = tf_types[::-1]

        # T_premultiply / T_postmultiply apply to the composed chain only (in
        # from_times_and_poses below), not to each dynamic joint
        joint_kwargs = {k: v for k, v in kwargs.items()
                        if k not in ('T_premultiply', 'T_postmultiply')}
        for joint_i in range(len(tf_types)):
            if tf_types[joint_i] == 'tf_static':
                T_parent_child.append(cls.static_tf_from_bag(path,
                    frame_chain[joint_i], frame_chain[joint_i+1], ros_distro=ros_distro,
                    tf_topic_namespace=tf_topic_namespace))
            elif tf_types[joint_i] == 'tf':
                T_parent_child.append(cls._from_bag_single_tf_joint(path,
                    frame_chain[joint_i], frame_chain[joint_i+1], ros_distro=ros_distro,
                    tf_topic_namespace=tf_topic_namespace, time_range=time_range, **joint_kwargs))
            else:
                assert False, "invalid tf type"

        times = []
        for joint_i in range(len(tf_types)-1, -1, -1):
            if tf_types[joint_i] == 'tf':
                times = T_parent_child[joint_i].times
                break
        assert len(times) > 0, "no times found"

        # trim to time_range: the dynamic joints are read with a margin around it so that poses
        # can be interpolated at its ends (see _from_bag_single_tf_joint)
        times = [t for t in times if (time_range is None or (t >= time_range[0] and t <= time_range[1]))]

        poses = []
        for t in times:
            T = np.eye(4)
            for joint_i in range(len(tf_types)):
                if tf_types[joint_i] == 'tf_static':
                    T = T @ T_parent_child[joint_i]
                elif tf_types[joint_i] == 'tf':
                    T = T @ T_parent_child[joint_i].pose(t)
                else:
                    assert False, "invalid tf type"
            poses.append(T)

        return cls.from_times_and_poses(times, poses, **kwargs)

    @classmethod
    def from_times_and_poses(cls, times, poses, **kwargs):
        """
        Create a PoseData object from times and poses.

        Args:
            times (np.array, shape(n,)): times of the poses
            poses (np.array, shape(n,4,4)): poses as rigid body transforms

        Returns:
            PoseData: PoseData object
        """
        poses = np.asarray(poses).reshape(-1, 4, 4)
        positions = poses[:, :3, 3]
        orientations = Rot.from_matrix(poses[:, :3, :3]).as_quat()
        return cls(times, positions, orientations, **kwargs)

    @classmethod
    def from_kitti(cls, path, kitti_sequence='00', interp=False, causal=False, time_tol=.1, t0=None, T_premultiply=None, T_postmultiply=None):
        """
        Create a PoseData object from a ROS bag file. Supports msg types PoseStamped and Odometry.

        Args:
            path (str): Path to directory that contains KITTI data.
            kitti_sequence (str): The KITTI sequence to use.
            interp (bool): interpolate between closest times, else choose the closest time.
            time_tol (float, optional): Tolerance used when finding a pose at a specific time. If
                no pose is available within tolerance, None is returned. Defaults to .1.
            t0 (float, optional): Local time at the first msg. If not set, uses global time from
                the data_file. Defaults to None.
            T_premultiply (np.array, shape(4,4)): Rigid transform to premultiply to the pose.
            T_postmultiply (np.array, shape(4,4)): Rigid transform to postmultiply to the pose.

        Returns:
            PoseData: PoseData object
        """
        data_file = os.path.expanduser(os.path.expandvars(path))
        dataset = pykitti.odometry(data_file, kitti_sequence)
        poses = np.asarray(dataset.poses)
        positions = poses[:, 0:3, -1]
        orientations = np.asarray([Rot.as_quat(Rot.from_matrix(poses[i, :3, :3])) for i in range(poses.shape[0])])
        times = np.asarray([d.total_seconds() for d in dataset.timestamps])
        P2 = dataset.calib.P_rect_20.reshape((3, 4)) # Left RGB camera
        k, r, t, _, _, _, _ = cv2.decomposeProjectionMatrix(P2)
        T_recorded_body = np.vstack([np.hstack([r, t[:3]]), np.asarray([0, 0, 0, 1])])
        T_postmultiply = T_recorded_body

        return cls(times, positions, orientations, interp=interp, causal=causal, time_tol=time_tol,
                   t0=t0, T_premultiply=T_premultiply, T_postmultiply=T_postmultiply)

    @classmethod
    def from_kitti_raw(cls, path, date=None, drive=None, kitti_sequence=None,
                       dataset_type='sync', frames=None,
                       interp=False, causal=False, time_tol=.1, t0=None,
                       T_premultiply=None, T_postmultiply=None, zero_times=False):
        """
        Create a PoseData object from a KITTI raw dataset with UTM poses.

        Uses OXTS/GPS data to produce poses in a UTM coordinate frame (euclidean,
        globally referenced), unlike from_kitti() which uses an arbitrary local frame.

        Args:
            path (str): Path to directory that contains KITTI raw data.
            date (str, optional): Date of the drive (e.g., '2011_10_03').
            drive (str, optional): Drive number (e.g., '0027').
            kitti_sequence (str, optional): Odometry sequence number (e.g., '00').
                Mutually exclusive with date/drive. Auto-selects date, drive, and
                frame range so timestamps align with from_kitti().
            dataset_type (str): 'sync' or 'extract'. Defaults to 'sync'.
            frames (range, optional): Frame range to load (e.g., range(0, 100)).
            interp (bool): interpolate between closest times, else choose the closest time.
            causal (bool): If True, only use past data for interpolation.
            time_tol (float, optional): Tolerance used when finding a pose at a specific time.
                Defaults to .1.
            t0 (float, optional): Local time at the first msg. Defaults to None.
            T_premultiply (np.array, shape(4,4)): Rigid transform to premultiply to the pose.
            T_postmultiply (np.array, shape(4,4)): Rigid transform to postmultiply to the pose.
                Defaults to T_cam2_imu (IMU to left RGB camera frame).
            zero_times (bool, optional): If True, subtract the first timestamp so times start
                at 0. If False (default), preserve raw Unix timestamps (UTC) from the dataset for
                easier syncing with externally-timestamped data. Defaults to False.

        Returns:
            PoseData: PoseData object
        """
        if kitti_sequence is not None:
            if date is not None or drive is not None:
                raise ValueError("Cannot specify both kitti_sequence and date/drive")
            if kitti_sequence not in KITTI_ODOM_TO_RAW:
                raise ValueError(f"Unknown sequence '{kitti_sequence}'. Known: {list(KITTI_ODOM_TO_RAW.keys())}")
            date, drive, start, end = KITTI_ODOM_TO_RAW[kitti_sequence]
            if frames is None:
                frames = range(start, end + 1)
        elif date is None or drive is None:
            raise ValueError("Must specify either kitti_sequence or both date and drive")

        data_file = os.path.expanduser(os.path.expandvars(path))
        dataset = pykitti.raw(data_file, date, drive, dataset=dataset_type, frames=frames)

        # Extract lat/lon/alt and convert to UTM
        lats = np.array([o.packet.lat for o in dataset.oxts])
        lons = np.array([o.packet.lon for o in dataset.oxts])
        alts = np.array([o.packet.alt for o in dataset.oxts])
        eastings, northings, _, _ = utm.from_latlon(lats, lons)
        positions = np.column_stack([eastings, northings, alts])

        # Build orientations from roll/pitch/yaw
        orientations = np.array([
            Rot.as_quat(Rot.from_euler('xyz', [o.packet.roll, o.packet.pitch, o.packet.yaw]))
            for o in dataset.oxts
        ])

        # Timestamps. pykitti returns naive datetimes; KITTI was recorded in UTC, and
        # downstream tools (e.g. kitti2mcap) interpret them as such. Force UTC so the
        # resulting epoch seconds match those tools' bag stamps.
        if zero_times:
            times = np.array([(t - dataset.timestamps[0]).total_seconds() for t in dataset.timestamps])
        else:
            times = np.array([t.replace(tzinfo=timezone.utc).timestamp() for t in dataset.timestamps])

        # Default T_postmultiply: IMU to cam2 (left RGB), matching from_kitti convention
        if T_postmultiply is None:
            T_postmultiply = np.linalg.inv(dataset.calib.T_cam2_imu)

        return cls(times, positions, orientations, interp=interp, causal=causal, time_tol=time_tol,
                   t0=t0, T_premultiply=T_premultiply, T_postmultiply=T_postmultiply)

    @classmethod
    def from_TUM_txt(cls, path, **kwargs):
        """
        Creates a PoseData object from a text-file contain pose information using the same format
            as the TUM dataset (timestamp, position xyz, quaterion xyzw).

        Args:
            path (str): Path to text file

        Returns:
            PoseData: PoseData object
        """
        data = np.genfromtxt(path)
        times = data[:,0]
        positions = data[:,1:4]
        orientations = data[:,4:]
        return cls(times, positions, orientations, **kwargs)

    def position(self, t: float):
        """
        Position at time t.

        Args:
            t (float): time

        Returns:
            np.array, shape(3,): position in xyz
        """
        if self.T_premultiply is not None or self.T_postmultiply is not None:
            return self.T_WB(t)[:3,3]
        else:
            return self._untransformed_position(t)

    def orientation(self, t: float):
        """
        Orientation at time t.

        Args:
            t (float): time

        Returns:
            np.array, shape(4,): orientation as a quaternion (x, y, z, w)
        """
        if self.T_premultiply is not None or self.T_postmultiply is not None:
            return Rot.from_matrix(self.T_WB(t)[:3,:3]).as_quat()
        else:
            return self._untransformed_orientation(t)

    def _untransformed_position(self, t):
        """
        Position at time t.

        Args:
            t (float): time

        Returns:
            np.array, shape(3,): position in xyz
        """
        return self.get_val(self.positions, t, interp=self.interp)

    def _untransformed_orientation(self, t):
        """
        Orientation at time t.

        Args:
            t (float): time

        Returns:
            np.array, shape(4,): orientation as a quaternion
        """
        idx = self.idx(t)
        if self.interp:
            if idx[0] == idx[1] or self.times[idx[0]] == self.times[idx[1]]:
                return self.orientations[idx[0]]
            orientations = Rot.from_quat(self.orientations[idx])
            slerp = Slerp(self.times[idx], orientations)
            return slerp(t).as_quat()
        else:
            return self.orientations[idx]

    def T_WB(self, t, multiply=True):
        """
        Transform from world to body frame (or pose of body within world frame) at time t.

        Args:
            t (float): time

        Returns:
            np.array, shape(4,4): Rigid body transform
        """
        position = self._untransformed_position(t)
        orientation = self._untransformed_orientation(t)
        if position is None or orientation is None:
            return None
        T_WB = np.eye(4)
        T_WB[:3,:3] = Rot.from_quat(orientation).as_matrix()
        T_WB[:3,3] = position
        if multiply:
            if self.T_premultiply is not None:
                T_WB = self.T_premultiply @ T_WB
            if self.T_postmultiply is not None:
                T_WB = T_WB @ self.T_postmultiply
        return T_WB

    def pose(self, t, multiply=True):
        """
        Pose at time t.

        Args:
            t (float): time

        Returns:
            np.array, shape(4,4): Rigid body transform
        """
        return self.T_WB(t, multiply=multiply)

    def all_poses(self, multiply: bool = True) -> np.ndarray:
        poses = self.untransformed_poses
        if not multiply:
            return poses
        if self.T_premultiply is not None:
            poses = np.einsum('ij,njk->nik', self.T_premultiply, poses, optimize=True)
        if self.T_postmultiply is not None:
            poses = np.einsum('nij,jk->nik', poses, self.T_postmultiply, optimize=True)
        return poses

    def inv(self, times=None) -> 'PoseData':
        """
        Returns a PoseData object with inverted poses
        """
        times = self.times if times is None else times

        poses_inv = []
        for ti in times:
            poses_inv.append(np.linalg.inv(self.pose(ti)))

        return PoseData.from_times_and_poses(
            times=times,
            poses=poses_inv,
            interp=self.interp,
            causal=self.causal,
            time_tol=self.time_tol,
        )

    def multiply(self, other: 'PoseData', times=None, **kwargs) -> 'PoseData':
        """
        Multiplies this PoseData object with another PoseData object.

        Args:
            other (PoseData): other PoseData object

        Returns:
            PoseData: Resulting PoseData object
        """
        if times is None:
            all_times = set(self.times.tolist() + other.times.tolist())
            times = np.array(sorted(list(all_times)))

        poses_mult = []
        for ti in self.times:
            poses_mult.append(self.pose(ti) @ other.pose(ti))

        if 'interp' not in kwargs and self.interp == other.interp:
            kwargs['interp'] = self.interp
        if 'causal' not in kwargs and self.causal == other.causal:
            kwargs['causal'] = self.causal
        if 'time_tol' not in kwargs:
            kwargs['time_tol'] = min(self.time_tol, other.time_tol)

        return PoseData.from_times_and_poses(
            times=self.times,
            poses=poses_mult,
            **kwargs
        )

    def copy(self) -> 'PoseData':
        """
        Returns a copy of the PoseData object.

        Returns:
            PoseData: copy of the PoseData object
        """
        return PoseData(
            times=self.times.copy(),
            positions=self.positions.copy(),
            orientations=self.orientations.copy(),
            interp=self.interp,
            causal=self.causal,
            time_tol=self.time_tol,
            t0=self.t0,
            T_premultiply=None if self.T_premultiply is None else self.T_premultiply.copy(),
            T_postmultiply=None if self.T_postmultiply is None else self.T_postmultiply.copy(),
        )

    def clip(self, t0, tf):
        """
        Clips the data to be between t0 and tf

        Args:
            t0 (float): start time
            tf (float): end time
        """
        idx0 = self.idx(t0) if not self.interp else self.idx(t0)[1]
        idxf = self.idx(tf) if not self.interp else self.idx(tf)[0]
        self.set_times(self.times[idx0:idxf])
        self.positions = self.positions[idx0:idxf]
        self.orientations = self.orientations[idx0:idxf]

    def path_length(self) -> float:
        """
        Returns the length of the path

        Returns:
            float: path length
        """
        return np.sum(np.linalg.norm(np.diff(self.positions, axis=0), axis=1))

    def plot2d(self, ax=None, dt=.1, t=None, t0=None, tf=None, axes='xy', 
        pose=False, trajectory=True, axis_len=1.0, **kwargs
    ) -> plt.Axes:
        """
        Plots the position data in 2D

        Args:
            ax (matplotlib.axes._subplots.AxesSubplot): axis to plot on. Defaults to None.
            dt (float, optional): time step to plot at if t is not provided. Defaults to .1.
            t (List[float], optional): list of times to plot. Uses dt, t0, and tf if not provided.
                Defaults to None.
            t0 (float, optional): start time. Defaults to self.t0.
            tf (float, optional): end time. Defaults to self.tf.
            axes (str, optional): axes to plot. Defaults to 'xy'.
            pose (bool, optional): whether to plot poses as coordinate frames. Defaults to False.
            trajectory (bool, optional): whether to plot trajectory as points. Defaults to True.
            axis_len (float, optional): length of the axes if plotting poses. Defaults to 1.0.

        Returns:
            matplotlib.axes._subplots.AxesSubplot: axis that was plotted on
        """
        assert trajectory or pose, "Must request plotting trajectory and/or pose"

        if ax is None:
            ax = plt.gca()

        assert len(axes) == 2, "axes must be a string of length 2"
        ax_idx = []
        for i in range(2):
            if 'x' == axes[i]:
                ax_idx.append(0)
            elif 'y' == axes[i]:
                ax_idx.append(1)
            elif 'z' == axes[i]:
                ax_idx.append(2)
            else:
                assert False, "axes must be a string of x, y, or z"

        t = self._get_time_array(t=t, dt=dt, t0=t0, tf=tf)

        if trajectory:
            positions = np.array([self.position(ti) for ti in t])
            ax.plot(positions[:,ax_idx[0]], positions[:,ax_idx[1]], **kwargs)
        if pose:
            for ti in t:
                for rob_ax, color in zip([0, 1, 2], ['red', 'green', 'blue']):
                    T_WB = self.T_WB(ti)
                    ax.plot([T_WB[ax_idx[0],3], T_WB[ax_idx[0],3] + axis_len*T_WB[ax_idx[0],rob_ax]],
                            [T_WB[ax_idx[1],3], T_WB[ax_idx[1],3] + axis_len*T_WB[ax_idx[1],rob_ax]], color=color)

        ax.set_xlabel(axes[0])
        ax.set_ylabel(axes[1])
        ax.set_aspect('equal')
        ax.grid(True)
        return ax

    def plot3d(self, ax=None, dt: float = .1, t: List[float] = None, t0: float = None,
            tf: float = None, pose: bool = False, trajectory: bool = True, axis_len: float = 1.0):
        """
        Creates a 3D plot of the pose data

        Args:
            ax (Matplotlib axis, optional): Axis on which to plot. If set to None, creates new
                axis. Defaults to None.
            dt (float, optional): Time separation between points if t is not provided.
                Defaults to .1.
            t (List[float], optional): List of times to plot points. Defaults to None.
            t0 (float, optional): First point to plot. If t0 and t are not provided, uses
                PoseData's t0. Defaults to None.
            tf (float, optional): Last point to plot. If tf and t are not provided, uses
                PoseData's tf. Defaults to None.
            pose (bool, optional): Whether to plot poses (as coordinate frames). Defaults to False.
            trajectory (bool, optional): Whether to plot the trajectory as points. Defaults to
                True.
            axis_len (float, optional): Length of the axes of coordinate frames if plotting poses.
                Defaults to 1.0.

        Returns:
            Matplotlib axis: axis on which plotting was done
        """

        if ax is None:
            ax = plt.figure().add_subplot(projection='3d')
        t = self._get_time_array(t=t, dt=dt, t0=t0, tf=tf)

        if trajectory:
            positions = np.array([self.position(ti) for ti in t])
            ax.plot(positions[:,0], positions[:,1], positions[:,2])

        if pose:
            for ti in t:
                for rob_ax, color in zip([0, 1, 2], ['red', 'green', 'blue']):
                    T_WB = self.T_WB(ti)
                    ax.plot([T_WB[0,3], T_WB[0,3] + axis_len*T_WB[0,rob_ax]],
                            [T_WB[1,3], T_WB[1,3] + axis_len*T_WB[1,rob_ax]],
                            [T_WB[2,3], T_WB[2,3] + axis_len*T_WB[2,rob_ax]],
                            color=color)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.set_aspect('equal')
        return ax
    
    def plot_over_time(self, dt: float = .1, t: List[float] = None, t0: float = None, tf: float = None,
                       axes='all', ax=None):
        """
        Plots the position and orientation data over time.

        Args:
            dt (float, optional): Time separation between points. Defaults to .1.
            t (List[float], optional): Specific times to be plotted. Defaults to None.
            t0 (float, optional): Start time if using dt. If None, uses self.t0. Defaults to None.
            tf (float, optional): End time if using dt. If None, uses self.tf. Defaults to None.
            axes (str, optional): Choose from ['all', 'xyz', 'rpy', 'x', y', 'z', 'roll', 'pitch', 'yaw'.
                If 'all', 'xyz', or 'rpy', cannot provide ax. Defaults to 'all'.
            ax (Matplotlib ax, optional): Matplotlib ax. Defaults to None.
        """
        t = self._get_time_array(t=t, dt=dt, t0=t0, tf=tf)

        assert axes in ['all', 'xyz', 'rpy', 'x', 'y', 'z', 'roll', 'pitch', 'yaw'], \
            "axes must be one of ['all', 'xyz', 'rpy', 'x', y', 'z', 'roll', 'pitch', 'yaw']"
        assert axes not in ['all', 'xyz', 'rpy'] or ax is None, \
            "Cannot provide ax if axes is 'all', 'xyz', or 'rpy'"
        
        if axes in ['all', 'xyz', 'rpy']:
            num_ax = 6 if axes == 'all' else 3
            if axes == 'all':
                axes_idx = [0, 1, 2, 3, 4, 5]
            elif axes == 'xyz':
                axes_idx = [0, 1, 2]
            else: # rpy
                axes_idx = [3, 4, 5]
        else:
            num_ax = 1
            axes_idx = np.where(np.array(['x', 'y', 'z', 'roll', 'pitch', 'yaw']) == axes)[0].tolist()

        if ax is None:
            fig, ax = plt.subplots(num_ax, 1)

        positions = np.array([self.position(ti) for ti in t])
        quats = np.array([self.orientation(ti) for ti in t])
        rpys = Rot.from_quat(quats).as_euler('ZYX', degrees=True)[:,::-1]
        vals = np.hstack([positions, rpys])

        for i, ax_idx in enumerate(axes_idx):
            ax_i = ax if num_ax == 1 else ax[i]
            ax_i.plot(t, vals[:,ax_idx])
            ax_i.set_xlabel('time (s)')
            ax_i.set_ylabel(['x (m)', 'y (m)', 'z (m)', 'roll (deg)', 'pitch (deg)', 'yaw (deg)'][ax_idx])
            ax_i.grid(True)
        return ax

    def to_evo(self):
        """
        Converts the PoseData object to an evo PoseTrajectory3D object.

        Returns:
            evo.core.trajectory.PoseTrajectory3D: evo PoseTrajectory3D object
        """
        if self.T_premultiply is not None or self.T_postmultiply is not None:
            assert False, "Cannot convert transformed poses to evo PoseTrajectory3D"
        quat_wxyz = self.orientations[:, [3,0,1,2]]
        return evo.core.trajectory.PoseTrajectory3D(self.positions, quat_wxyz, self.times)

    def to_csv(self, path, csv_options=KIMERA_MULTI_GT_CSV_OPTIONS):
        """
        Converts the PoseData object to a csv file.

        Args:
            path (str): Path to save the csv file
            csv_options (dict): Can include dict of structure: dict['col'], dict['col_nums'] which
                map to dicts containing keys of 'time', 'position', and 'orientation' and the
                corresponding column names and numbers. csv_options['timescale'] can be given if
                the time column is not in seconds.
        """
        assert csv_options == KIMERA_MULTI_GT_CSV_OPTIONS, \
            "Only KIMERA_MULTI_GT_CSV_OPTIONS is supported"
        data_headers = [csv_options['cols']['time'] + csv_options['cols']['position'] \
            + csv_options['cols']['orientation']]
        transforms = self.all_poses()
        orientations = Rot.from_matrix(transforms[:,:3,:3]).as_quat()
        times = (self.times / csv_options['timescale']).astype(np.int64)
        data_names = f"{csv_options['cols']['time'][0]}"
        for p in csv_options['cols']['position']:
            data_names += f",{p}"
        for o in csv_options['cols']['orientation']:
            data_names += f",{o}"
        data = np.rec.fromarrays([times, transforms[:,0,3], transforms[:,1,3], transforms[:,2,3],
                        orientations[:,3], orientations[:,0], orientations[:,1], orientations[:,2]],
                        names=data_names)

        with open(path, 'w') as f:
            writer = csv.writer(f)
            writer.writerow(data.dtype.names)
            writer.writerows(data)

    @classmethod
    def any_static_tf_from_bag(
            cls, path: str, parent_frame: str, child_frame: str,
            ros_distro=None, tf_topic_namespace=None
        ):
        """
        Extracts a static transform from a ROS bag file. Differs from static_tf_from_bag in that
        the parent need not be ancestor of the child in the tf tree. Transform is returned as T^parent_child,
        where T is a 4x4 rigid body transform and expresses the pose of the child in the parent frame,
        which is equivalent to the transformation from the child frame to the parent frame.

        Args:
            parent_frame (str): parent frame
            child_frame (str): child frame
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            tf_topic_namespace (str, optional): Read /<tf_topic_namespace>/tf_static instead of
                /tf_static. Defaults to None.

        Returns:
            np.array, shape(4,4): static transform
        """
        tf_tree = cls.static_tf_dict_from_bag(path, ros_distro=ros_distro, tf_topic_namespace=tf_topic_namespace)

        tf_roots = []
        for _, (parent_frame_id, _) in tf_tree.items():
            if parent_frame_id not in tf_tree:
                tf_roots.append(parent_frame_id)

        assert len(tf_roots) > 0, f'tf_static tree has no root in bag file {path}'

        for tf_root in tf_roots:
            try:
                T_root_f1 = PoseData.static_tf_from_bag(path, tf_root, parent_frame, tf_tree=tf_tree, ros_distro=ros_distro) \
                            if parent_frame != tf_root else np.eye(4)
                T_root_f2 = PoseData.static_tf_from_bag(path, tf_root, child_frame, tf_tree=tf_tree, ros_distro=ros_distro) \
                            if child_frame != tf_root else np.eye(4)

                return np.linalg.inv(T_root_f1) @ T_root_f2
            except:
                continue

        assert False, f'transform lookup from {parent_frame} to {child_frame} failed'


    @classmethod
    def static_tf_from_bag(
            cls, path: str, parent_frame: str, child_frame: str, tf_tree=None,
            ros_distro=None, tf_topic_namespace=None
        ):
        """
        Extracts a static transform from a ROS bag file. Transform is returned as T^parent_child,
        where T is a 4x4 rigid body transform and expresses the pose of the child in the parent frame,
        which is equivalent to the transformation from the child frame to the parent frame.

        Args:
            parent_frame (str): parent frame
            child_frame (str): child frame
            tf_tree (dict, optional): Pre-computed static transform dictionary. Defaults to None.
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            tf_topic_namespace (str, optional): Read /<tf_topic_namespace>/tf_static instead of
                /tf_static (if tf_tree is not given). Defaults to None.

        Returns:
            np.array, shape(4,4): static transform
        """
        if tf_tree is None:
            tf_tree = cls.static_tf_dict_from_bag(
                path, ros_distro=ros_distro, tf_topic_namespace=tf_topic_namespace
            )

        if child_frame not in tf_tree:
            assert False, f"child_frame {child_frame} not found in bag file {path}"

        # compute transform by traversing up the tree from the child frame to the parent frame
        # T_parent_child = T_parent_child1 * T_child1_child2 * ... * T_childN_child
        T_chain = []
        child = child_frame
        while child != parent_frame:
            if child not in tf_tree:
                assert False, f"parent_frame {parent_frame} not found in bag file {path}"
            parent, transform = tf_tree[child]
            Ti = np.eye(4)
            Ti[:3,:3] = Rot.from_quat([transform.rotation.x, transform.rotation.y,
                                      transform.rotation.z, transform.rotation.w]).as_matrix()
            Ti[:3,3] = [transform.translation.x, transform.translation.y, transform.translation.z]
            # transform msg is T_child_parent, the pose of the parent in the child frame or the
            # transform from parent to child we want in the form T_parent_child so invert
            # actually it seems like this is not true (ROS documentation is a bit confusing)
            # Ti = np.linalg.inv(Ti)
            T_chain.insert(0, Ti)
            child = parent

        T = np.eye(4)
        for Ti in T_chain:
            T = T @ Ti

        return T

    @classmethod
    def static_tf_dict_from_bag(cls, path: str, ros_distro=None, tf_topic_namespace=None):
        """Returns a dictionary of static transforms from a ROS bag file. The dictionary maps
        child_frame_id to a tuple of (parent_frame_id, transform_msg).

        Args:
            path (str): Path to ROS bag.
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            tf_topic_namespace (str, optional): Read /<tf_topic_namespace>/tf_static instead of
                /tf_static. Defaults to None.

        Returns:
            dict: Static transform dictionary
        """
        typestore = cls.distro_to_typestore(ros_distro)
        tf_tree = {}
        with AnyReader([Path(os.path.expanduser(os.path.expandvars(path)))], default_typestore=typestore) as reader:
            _, tf_static_topic = tf_topics(tf_topic_namespace)
            connections = [x for x in reader.connections if x.topic == tf_static_topic]
            if len(connections) == 0:
                assert False, f"topic {tf_static_topic} not found in bag file {path}"
            for (connection, timestamp, rawdata) in iter_raw_messages(reader, connections):
                msg = reader.deserialize(rawdata, connection.msgtype)
                if type(msg).__name__ == 'tf2_msgs__msg__TFMessage':
                    for transform_msg in msg.transforms:
                        # ignore a transform from a frame to itself
                        if transform_msg.header.frame_id == transform_msg.child_frame_id:
                            continue
                        tf_tree[transform_msg.child_frame_id] = (transform_msg.header.frame_id, transform_msg.transform)
        return tf_tree

    @classmethod
    def _tf_tree_from_bag(cls, path: str, ros_distro=None, tf_topic_namespace=None):
        """
        Returns a dict where each key is a child frame id and the value is a tuple including the parent frame id and
        whether the tf is static or dynamic.

        Args:
            path (str): Path to ROS bag.
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            tf_topic_namespace (str, optional): Read /<tf_topic_namespace>/tf and
                /<tf_topic_namespace>/tf_static instead of /tf and /tf_static. Defaults to None.

        Returns:
            dict: tf tree dictionary
        """
        typestore = cls.distro_to_typestore(ros_distro)
        tf_tree = {}
        with AnyReader([Path(os.path.expanduser(os.path.expandvars(path)))], default_typestore=typestore) as reader:
            for tf_type, topic in zip(['tf', 'tf_static'], tf_topics(tf_topic_namespace)):
                connections = [x for x in reader.connections if x.topic == topic]
                if len(connections) == 0:
                    # (iter_raw_messages would read every topic)
                    continue
                for (connection, timestamp, rawdata) in iter_raw_messages(reader, connections):
                    msg = reader.deserialize(rawdata, connection.msgtype)
                    if type(msg).__name__ == 'tf2_msgs__msg__TFMessage':
                        for transform_msg in msg.transforms:
                            # if has appeared multiple times, check that the parent is the same
                            if transform_msg.child_frame_id in tf_tree:
                                if tf_tree[transform_msg.child_frame_id][1] != transform_msg.header.frame_id:
                                    print(f"WARNING: child frame {transform_msg.child_frame_id} has multiple parents:" 
                                          f"{tf_tree[transform_msg.child_frame_id][1]} and {transform_msg.header.frame_id}")
                                if tf_tree[transform_msg.child_frame_id][0] != tf_type:
                                    print(f"WARNING: child frame {transform_msg.child_frame_id} has multiple tf types:" 
                                          f"{tf_tree[transform_msg.child_frame_id][0]} and {tf_type}")
                            else:
                                tf_tree[transform_msg.child_frame_id] = (tf_type, transform_msg.header.frame_id)
        return tf_tree

    @classmethod
    def _from_bag_single_tf_joint(cls, path: str, parent_frame: str, child_frame: str, ros_distro=None,
                                  tf_topic_namespace=None, time_range=None, **kwargs):
        """
        Extracts a dynamic transform from a ROS bag file in the form of a PoseData object.
        Transform is returned as T^parent_child, where T is a 4x4 rigid body transform and expresses
        the pose of the child in the parent frame, which is equivalent to the transformation
        from the child frame to the parent frame.

        Args:
            parent_frame (str): parent frame
            child_frame (str): child frame
            ros_distro (str, optional): ROS2 distribution for typestore selection.
                Options: 'foxy', 'humble', 'jazzy'. Defaults to None.
            tf_topic_namespace (str, optional): Read /<tf_topic_namespace>/tf instead of /tf.
                Defaults to None.
            time_range (list, shape=(2,), optional): Absolute times; only messages recorded
                within this range (plus a margin, so poses can be interpolated at its ends) are
                read. Defaults to None.

        Returns:
            PoseData: PoseData object
        """
        typestore = cls.distro_to_typestore(ros_distro)
        start, stop = None, None
        if time_range is not None:
            # bag record times can differ from the header stamps
            margin = TF_TIME_RANGE_MARGIN_S + kwargs.get('time_tol', .1)
            start = int((time_range[0] - margin) * 1e9)
            stop = int((time_range[1] + margin) * 1e9)
        times = []
        positions = []
        orientations = []

        with AnyReader([Path(os.path.expanduser(os.path.expandvars(path)))], default_typestore=typestore) as reader:
            tf_topic, _ = tf_topics(tf_topic_namespace)
            connections = [x for x in reader.connections if x.topic == tf_topic]
            if len(connections) == 0:
                assert False, f"topic {tf_topic} not found in bag file {path}"
            for (connection, timestamp, rawdata) in iter_raw_messages(reader, connections, start=start, stop=stop):
                msg = reader.deserialize(rawdata, connection.msgtype)
                if type(msg).__name__ == 'tf2_msgs__msg__TFMessage':
                    for transform_msg in msg.transforms:
                        if transform_msg.child_frame_id == child_frame and transform_msg.header.frame_id == parent_frame:
                            times.append(transform_msg.header.stamp.sec + transform_msg.header.stamp.nanosec*1e-9)
                            positions.append([transform_msg.transform.translation.x,
                                              transform_msg.transform.translation.y,
                                              transform_msg.transform.translation.z])
                            orientations.append([transform_msg.transform.rotation.x,
                                                 transform_msg.transform.rotation.y,
                                                 transform_msg.transform.rotation.z,
                                                 transform_msg.transform.rotation.w])
        # tf messages are not always recorded in header stamp order (and may be repeated): sort
        # by stamp and keep one pose per stamp
        times, unique_idx = np.unique(times, return_index=True)
        positions = np.array(positions).reshape(-1, 3)[unique_idx]
        orientations = np.array(orientations).reshape(-1, 4)[unique_idx]
        return cls(times, positions, orientations, **kwargs)
