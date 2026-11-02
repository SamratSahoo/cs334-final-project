import time
from dataclasses import dataclass, field

import pytest
from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
from cyclonedds.domain import DomainParticipant
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.annotations import final
from cyclonedds.idl.types import float64
from cyclonedds.qos import Policy, Qos
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from cyclonedds.util import duration

from orchestra.robots import dds

DOMAIN = 87


@dataclass
@final
class Vector3(IdlStruct, typename="geometry_msgs::msg::dds_::Vector3_"):
    x: float64 = 0.0
    y: float64 = 0.0
    z: float64 = 0.0


@dataclass
@final
class Twist(IdlStruct, typename="geometry_msgs::msg::dds_::Twist_"):
    linear: Vector3 = field(default_factory=Vector3)
    angular: Vector3 = field(default_factory=Vector3)


@dataclass
@final
class String(IdlStruct, typename="std_msgs::msg::dds_::String_"):
    data: str = ""


QOS = Qos(
    Policy.Reliability.Reliable(duration(milliseconds=100)),
    Policy.DataRepresentation(use_cdrv0_representation=True),
)


def wait_for(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_ros_naming_conventions():
    assert dds.to_dds_topic("/gita/cmd_vel") == "rt/gita/cmd_vel"
    assert dds.to_ros_name("rt/gita/cmd_vel") == ("topic", "/gita/cmd_vel")
    assert dds.to_ros_name("rq/fake/get_parametersRequest") == ("service", "/fake/get_parameters")
    assert dds.to_ros_type("geometry_msgs::msg::dds_::Twist_") == "geometry_msgs/msg/Twist"
    assert dds.MESSAGE_TYPES[dds.TWIST].dds_name == b"geometry_msgs::msg::dds_::Twist_"


def test_domain_config_is_absent_unless_needed():
    assert dds.domain_config() is None
    config = dds.domain_config("en0", ["10.0.0.5"])
    assert 'name="en0"' in config
    assert 'address="10.0.0.5"' in config


def test_published_messages_arrive_with_correct_values():
    participant = DomainParticipant(DOMAIN)
    twist_reader = DataReader(participant, Topic(participant, "rt/t", Twist), qos=QOS)
    text_reader = DataReader(participant, Topic(participant, "rt/s", String), qos=QOS)

    ros = dds.RosPublisherSet(DOMAIN)
    assert wait_for(lambda: ros.subscriber_count("/t", dds.TWIST) == 1)
    assert wait_for(lambda: ros.subscriber_count("/s", "std_msgs/msg/String") == 1)
    ros.publish_twist("/t", 0.25, -0.5)
    ros.publish_value("/s", "std_msgs/msg/String", "stand")

    twists: list[Twist] = []
    assert wait_for(lambda: twists.extend(twist_reader.take(N=4)) or twists)
    assert twists[0].linear.x == pytest.approx(0.25)
    assert twists[0].angular.z == pytest.approx(-0.5)

    texts: list[String] = []
    assert wait_for(lambda: texts.extend(text_reader.take(N=4)) or texts)
    assert texts[0].data == "stand"
    ros.close()


def test_writers_do_not_advertise_type_information():
    """Regression guard: this field gets Foxy nodes OOM-killed during discovery."""
    observer = DomainParticipant(DOMAIN + 1)
    watcher = BuiltinDataReader(observer, BuiltinTopicDcpsPublication)
    ros = dds.RosPublisherSet(DOMAIN + 1)
    ros.publish_twist("/guarded", 0.0, 0.0)

    found = []

    def seen():
        found.extend(
            sample
            for sample in watcher.take(N=32)
            if getattr(sample, "topic_name", "") == "rt/guarded"
        )
        return found

    assert wait_for(seen)
    assert found[0].type_id is None
    ros.close()


def test_a_topic_with_no_listener_reports_zero_subscribers():
    ros = dds.RosPublisherSet(DOMAIN + 2)
    assert ros.subscriber_count("/nobody", dds.TWIST) == 0
    ros.close()


def test_scan_lists_topics_on_the_domain():
    domain = DOMAIN + 3
    ros = dds.RosPublisherSet(domain)
    ros.publish_twist("/scanned", 0.0, 0.0)
    topics = {topic.name: topic for topic in dds.scan(domain, seconds=0.5)}
    assert topics["/scanned"].type == dds.TWIST
    assert topics["/scanned"].publishers == 1
    ros.close()


def test_unknown_message_types_are_rejected_clearly():
    ros = dds.RosPublisherSet(DOMAIN + 4)
    with pytest.raises(KeyError):
        ros.publish_value("/x", "custom_msgs/msg/Unknown", 1)
    ros.close()
