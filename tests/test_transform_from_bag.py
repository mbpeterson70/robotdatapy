import warnings

import numpy as np
import pytest
from rosbags import rosbag1, rosbag2
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from scipy.spatial.transform import Rotation as Rot

from robotdatapy.data import PoseData

# TF tree of the test bag (ROS 2 mcap, ROS 2 sqlite3, and ROS 1):
#   odom -> body (/tf, moving)
#   body -> mount -> cam (/tf_static)
#   body -> imu (/tf_static)
#   body -> lidar (/tf, first published at N_LIDAR_START with T_BODY_LIDAR_FIRST, then moves)
#   world -> other (/tf_static, a second tree)
N_TF = 20
N_LIDAR_START = 5


def make_T(xyz, euler_deg):
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


T_BODY_MOUNT = make_T([0.4, 0.05, 0.2], [0, 10, 0])
T_MOUNT_CAM = make_T([0.02, 0.06, 0.0], [-90, 0, -90])
T_BODY_IMU = make_T([-0.1, 0.0, 0.3], [180, 0, 0])
T_BODY_CAM = T_BODY_MOUNT @ T_MOUNT_CAM
T_WORLD_OTHER = make_T([1, 2, 3], [0, 0, 45])
T_BODY_LIDAR_FIRST = make_T([0.1, 0.0, 0.5], [0, 0, 3])


def T_odom_body(k):
    return make_T([0.1 * k, 0.02 * k, 0.0], [0, 0, 2 * k])


def T_body_lidar(k):
    # moves after its first message
    return T_BODY_LIDAR_FIRST @ make_T([0.01 * (k - N_LIDAR_START), 0, 0], [0, 0, 0])


BAG_STORAGES = ("mcap", "sqlite3", "ros1")


def write_tf_bag(path, storage, namespace=""):
    """Writes the test TF tree to a ROS 2 bag ("mcap" or "sqlite3" storage) or a ROS 1 bag
    ("ros1"; path gets a .bag suffix). Returns the bag's path."""
    ros1 = storage == "ros1"
    typestore = get_typestore(Stores.ROS1_NOETIC if ros1 else Stores.ROS2_HUMBLE)
    if ros1:
        # rosbags' ROS 1 typestore has no tf2_msgs
        typestore.register(get_types_from_msg(
            "geometry_msgs/TransformStamped[] transforms", "tf2_msgs/msg/TFMessage"))
    TFMessage = typestore.types["tf2_msgs/msg/TFMessage"]
    TransformStamped = typestore.types["geometry_msgs/msg/TransformStamped"]
    Transform = typestore.types["geometry_msgs/msg/Transform"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Quaternion = typestore.types["geometry_msgs/msg/Quaternion"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]

    serialize = typestore.serialize_ros1 if ros1 else typestore.serialize_cdr
    header_seq = {"seq": 0} if ros1 else {}  # ROS 1 headers have a sequence number

    def tf(parent, child, T, t_ns):
        q = Rot.from_matrix(T[:3, :3]).as_quat()
        return TransformStamped(
            header=Header(stamp=Time(sec=t_ns // 10**9, nanosec=t_ns % 10**9), frame_id=parent,
                          **header_seq),
            child_frame_id=child,
            transform=Transform(translation=Vector3(x=T[0, 3], y=T[1, 3], z=T[2, 3]),
                                rotation=Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])))

    def write(writer, conn, transforms, t_ns):
        msg = TFMessage(transforms=transforms)
        writer.write(conn, t_ns, serialize(msg, TFMessage.__msgtype__))

    if ros1:
        path = path.with_suffix(".bag")
        writer = rosbag1.Writer(path)
    else:
        plugin = {"mcap": rosbag2.StoragePlugin.MCAP, "sqlite3": rosbag2.StoragePlugin.SQLITE3}
        writer = rosbag2.Writer(path, version=8, storage_plugin=plugin[storage])
    t0_ns = 100 * 10**9
    with writer:
        static_conn = writer.add_connection(
            f"{namespace}/tf_static", TFMessage.__msgtype__, typestore=typestore)
        tf_conn = writer.add_connection(f"{namespace}/tf", TFMessage.__msgtype__, typestore=typestore)
        write(writer, static_conn, [tf("body", "mount", T_BODY_MOUNT, t0_ns),
                                    tf("mount", "cam", T_MOUNT_CAM, t0_ns),
                                    tf("cam", "cam", np.eye(4), t0_ns),  # ignored: frame to itself
                                    tf("body", "imu", T_BODY_IMU, t0_ns),
                                    tf("world", "other", T_WORLD_OTHER, t0_ns)], t0_ns)
        for k in range(N_TF):
            t_ns = t0_ns + k * 100_000_000
            transforms = [tf("odom", "body", T_odom_body(k), t_ns)]
            if k >= N_LIDAR_START:
                transforms.append(tf("body", "lidar", T_body_lidar(k), t_ns))
            write(writer, tf_conn, transforms, t_ns)
    return path


@pytest.fixture(params=BAG_STORAGES)
def bag(request, tmp_path):
    return str(write_tf_bag(tmp_path / "bag", request.param))


@pytest.fixture(params=BAG_STORAGES)
def namespaced_bag(request, tmp_path):
    return str(write_tf_bag(tmp_path / "ns_bag", request.param, namespace="/robot"))


# static_transform_from_bag

def test_static_chain(bag):
    np.testing.assert_allclose(PoseData.static_transform_from_bag(bag, "body", "cam"), T_BODY_CAM,
                               atol=1e-9)
    np.testing.assert_allclose(PoseData.static_transform_from_bag(bag, "mount", "cam"), T_MOUNT_CAM,
                               atol=1e-9)
    np.testing.assert_allclose(PoseData.static_transform_from_bag(bag, "cam", "cam"), np.eye(4))


def test_any_two_frames_of_a_tree(bag):
    # child to ancestor
    np.testing.assert_allclose(PoseData.static_transform_from_bag(bag, "cam", "body"),
                               np.linalg.inv(T_BODY_CAM), atol=1e-9)
    # siblings
    np.testing.assert_allclose(PoseData.static_transform_from_bag(bag, "cam", "imu"),
                               np.linalg.inv(T_BODY_CAM) @ T_BODY_IMU, atol=1e-9)
    np.testing.assert_allclose(
        PoseData.static_transform_from_bag(bag, "lidar", "cam", allow_tf_topic=True),
        np.linalg.inv(T_BODY_LIDAR_FIRST) @ T_BODY_CAM, atol=1e-9)


def test_only_tf_static_is_read_unless_needed(bag, monkeypatch):
    read_topics = set()
    iter_tf_transforms = PoseData._iter_tf_transforms

    def spy(reader, topic):
        for msg in iter_tf_transforms(reader, topic):
            read_topics.add(topic)
            yield msg

    monkeypatch.setattr(PoseData, "_iter_tf_transforms", staticmethod(spy))
    # body is the root of the /tf_static tree (its parent, odom, is on /tf)
    for parent, child in [("body", "cam"), ("cam", "body"), ("cam", "imu")]:
        PoseData.static_transform_from_bag(bag, parent, child)
    assert read_topics == {"/tf_static"}


def test_tf_topic_links_need_allow_tf_topic(bag):
    with pytest.raises(ValueError, match=r"odom -> body.*allow_tf_topic"):
        PoseData.static_transform_from_bag(bag, "odom", "cam")
    with pytest.raises(ValueError, match=r"body -> lidar.*allow_tf_topic"):
        PoseData.static_transform_from_bag(bag, "body", "lidar")
    with pytest.raises(ValueError, match=r"body -> lidar.*allow_tf_topic"):
        PoseData.static_transform_from_bag(bag, "cam", "lidar")


def test_tf_topic_links_use_their_first_message(bag):
    np.testing.assert_allclose(
        PoseData.static_transform_from_bag(bag, "body", "lidar", allow_tf_topic=True),
        T_BODY_LIDAR_FIRST, atol=1e-9)
    np.testing.assert_allclose(
        PoseData.static_transform_from_bag(bag, "odom", "cam", allow_tf_topic=True),
        T_odom_body(0) @ T_BODY_CAM, atol=1e-9)


def test_misspelled_child_frame_is_named(bag):
    with pytest.raises(ValueError, match=r"child_frame cma not found.*did you mean cam"):
        PoseData.static_transform_from_bag(bag, "body", "cma")


def test_misspelled_parent_frame_is_named(bag):
    with pytest.raises(ValueError, match=r"parent_frame bdy not found.*did you mean body"):
        PoseData.static_transform_from_bag(bag, "bdy", "cam", allow_tf_topic=True)


def test_frames_of_different_trees_name_their_roots(bag):
    with pytest.raises(ValueError, match=r"different TF trees.*roots world and odom"):
        PoseData.static_transform_from_bag(bag, "other", "cam", allow_tf_topic=True)


def test_tf_topic_namespace(namespaced_bag):
    np.testing.assert_allclose(
        PoseData.static_transform_from_bag(namespaced_bag, "body", "cam", tf_topic_namespace="robot"),
        T_BODY_CAM, atol=1e-9)
    with pytest.raises(ValueError, match=r"neither /tf_static nor /tf"):
        PoseData.static_transform_from_bag(namespaced_bag, "body", "cam")


# deprecated lookups

@pytest.mark.parametrize("deprecated", ["static_tf_from_bag", "any_static_tf_from_bag"])
def test_deprecated_lookups_warn_and_match(bag, deprecated):
    for parent, child in [("body", "cam"), ("cam", "imu")]:
        with pytest.warns(DeprecationWarning, match=f"{deprecated} is deprecated"):
            T = getattr(PoseData, deprecated)(bag, parent, child)
        np.testing.assert_array_equal(T, PoseData.static_transform_from_bag(bag, parent, child))
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match=r"allow_tf_topic"):
        getattr(PoseData, deprecated)(bag, "body", "lidar")


def test_static_tf_from_bag_warns_only_if_tf_tree_is_passed(bag):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        T = PoseData.static_tf_from_bag(bag, "body", "cam", tf_tree={})
        PoseData.static_tf_from_bag(bag, "body", "cam")
    np.testing.assert_allclose(T, T_BODY_CAM, atol=1e-9)
    unused = [w for w in caught if "no longer uses tf_tree" in str(w.message)]
    assert len(unused) == 1 and unused[0].category is UserWarning


def test_static_tf_dict_from_bag(bag):
    tf_dict = PoseData.static_tf_dict_from_bag(bag)
    assert {child: parent for child, (parent, _) in tf_dict.items()} == {
        "mount": "body", "cam": "mount", "imu": "body", "other": "world"}
    with pytest.raises(ValueError, match=r"topic /robot/tf_static not found"):
        PoseData.static_tf_dict_from_bag(bag, tf_topic_namespace="robot")


# from_dict / resolve_transform_lookups

def test_from_dict_looks_up_t_postmultiply_in_its_own_bag(bag):
    odom = {"type": "bag_tf", "path": bag, "parent_frame": "odom", "child_frame": "body"}
    raw = PoseData.from_dict(odom)
    cam = PoseData.from_dict({**odom, "T_postmultiply": {"parent_frame": "body",
                                                         "child_frame": "cam"}})
    for t in raw.times:
        np.testing.assert_allclose(cam.pose(t), raw.pose(t) @ T_BODY_CAM, atol=1e-9)


def test_lookup_passes_allow_tf_topic_and_explicit_path(bag):
    resolved = PoseData.resolve_transform_lookups({
        "type": "csv", "path": "unused.csv",
        "T_premultiply": {"parent_frame": "odom", "child_frame": "body", "path": bag,
                          "allow_tf_topic": True}})
    np.testing.assert_allclose(resolved["T_premultiply"], T_odom_body(0), atol=1e-9)


def test_lookup_without_a_bag_needs_a_path():
    with pytest.raises(ValueError, match=r"needs a path"):
        PoseData.from_dict({"type": "csv", "path": "unused.csv",
                            "T_postmultiply": {"parent_frame": "body", "child_frame": "cam"}})


def test_malformed_lookups_raise_value_error():
    base = {"type": "bag", "path": "unused", "topic": "/odom"}
    with pytest.raises(ValueError, match=r"unknown keys \['child'\]"):
        PoseData.resolve_transform_lookups(
            {**base, "T_postmultiply": {"parent_frame": "body", "child": "cam"}})
    with pytest.raises(ValueError, match=r"missing child_frame"):
        PoseData.resolve_transform_lookups({**base, "T_postmultiply": {"parent_frame": "body"}})


def test_matrices_are_reshaped_and_the_input_is_not_modified(bag):
    lookup = {"parent_frame": "body", "child_frame": "cam"}
    pose_data_dict = {"type": "bag", "path": bag, "topic": "/odom",
                      "T_premultiply": np.eye(4).flatten().tolist(), "T_postmultiply": lookup}
    resolved = PoseData.resolve_transform_lookups(pose_data_dict)
    np.testing.assert_array_equal(resolved["T_premultiply"], np.eye(4))
    assert resolved["T_premultiply"].shape == (4, 4)
    assert pose_data_dict["T_postmultiply"] is lookup
    assert isinstance(pose_data_dict["T_premultiply"], list)
