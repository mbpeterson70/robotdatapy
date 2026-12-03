import numpy as np
import pytest
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from robotdatapy.data import ImgData

TOPIC = "/cam/image"
N_FRAMES = 30
RECORD_DELAY_NS = 200_000_000


def stamp_s(k):
    return 100 + k * 0.1


@pytest.fixture(params=[StoragePlugin.MCAP, StoragePlugin.SQLITE3], ids=["mcap", "sqlite3"])
def bag(request, tmp_path):
    """Bag with N_FRAMES 4x6 mono8 images at 10 Hz; image k has header stamp stamp_s(k), every
    pixel equal to k, and is recorded RECORD_DELAY_NS after its stamp."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    Image = typestore.types["sensor_msgs/msg/Image"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]
    path = tmp_path / "bag"
    with Writer(path, version=8, storage_plugin=request.param) as writer:
        conn = writer.add_connection(TOPIC, Image.__msgtype__, typestore=typestore)
        for k in range(N_FRAMES):
            sec, nanosec = 100 + k // 10, (k % 10) * 100_000_000
            msg = Image(header=Header(stamp=Time(sec=sec, nanosec=nanosec), frame_id="cam"), height=4,
                        width=6, encoding="mono8", is_bigendian=0, step=6,
                        data=np.full(24, k, dtype=np.uint8))
            writer.write(conn, sec * 10**9 + nanosec + RECORD_DELAY_NS,
                         typestore.serialize_cdr(msg, Image.__msgtype__))
    return path


def frame_ids(img_data):
    return [int(img_data.img(t)[0, 0]) for t in img_data.times]


def test_times_loads_the_closest_image_within_tolerance(bag):
    img_data = ImgData.from_bag(bag, TOPIC, times=[100.31, 100.5, 105.0], time_tol=0.05)
    assert frame_ids(img_data) == [3, 5]
    np.testing.assert_allclose(img_data.times, [stamp_s(3), stamp_s(5)])


def test_closest_image_wins_when_several_are_within_tolerance(bag):
    assert frame_ids(ImgData.from_bag(bag, TOPIC, times=[100.33], time_tol=0.15)) == [3]
    assert frame_ids(ImgData.from_bag(bag, TOPIC, times=[100.37], time_tol=0.15)) == [4]


def test_requested_times_sharing_their_closest_image_load_it_once(bag):
    img_data = ImgData.from_bag(bag, TOPIC, times=[100.29, 100.31, 100.3], time_tol=0.05)
    assert frame_ids(img_data) == [3]


def test_times_window_is_searched_in_recording_time(bag):
    assert len(ImgData.from_bag(bag, TOPIC, times=[101.0], times_window=0.1).times) == 0
    assert frame_ids(ImgData.from_bag(bag, TOPIC, times=[101.0], times_window=0.3)) == [10]


def test_requesting_every_stamp_matches_reading_the_whole_topic(bag):
    full = ImgData.from_bag(bag, TOPIC)
    picked = ImgData.from_bag(bag, TOPIC, times=list(reversed(full.times)))
    np.testing.assert_array_equal(picked.times, full.times)
    assert frame_ids(picked) == frame_ids(full) == list(range(N_FRAMES))


def test_times_cannot_be_combined_with_time_range(bag):
    with pytest.raises(AssertionError):
        ImgData.from_bag(bag, TOPIC, times=[100.3], time_range=[100.0, 101.0])
