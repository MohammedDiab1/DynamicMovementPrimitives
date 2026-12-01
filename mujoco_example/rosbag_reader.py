"""Minimal reader for uncompressed ROS1 bag files (format 2.0).

Only what this example needs: it walks the records of a bag, and decodes
sensor_msgs/JointState messages. No ROS installation is required.
Bags with bz2/lz4 compressed chunks are not supported.
"""
import struct


def _read_fields(buf):
    """Decode a record header: a sequence of <uint32 len><name>=<value>."""
    fields = {}
    pos = 0
    while pos < len(buf):
        (flen,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        name, _, value = buf[pos:pos + flen].partition(b"=")
        fields[name.decode()] = value
        pos += flen
    return fields


def _records(buf, pos=0):
    """Yield (header_fields, data_bytes) for every record in buf."""
    end = len(buf)
    while pos + 4 <= end:
        (hlen,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        header = _read_fields(buf[pos:pos + hlen])
        pos += hlen
        (dlen,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        yield header, buf[pos:pos + dlen]
        pos += dlen


def _decode_joint_state(data):
    """Decode a serialized sensor_msgs/JointState message."""
    pos = 0
    seq, secs, nsecs, flen = struct.unpack_from("<IIII", data, pos)
    pos += 16 + flen                      # skip frame_id
    (n,) = struct.unpack_from("<I", data, pos)
    pos += 4
    names = []
    for _ in range(n):
        (slen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        names.append(data[pos:pos + slen].decode())
        pos += slen
    arrays = []
    for _ in range(3):                    # position, velocity, effort
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        arrays.append(list(struct.unpack_from("<%dd" % n, data, pos)))
        pos += 8 * n
    return {"stamp": secs + nsecs * 1e-9, "name": names,
            "position": arrays[0], "velocity": arrays[1], "effort": arrays[2]}


def read_joint_states(path, topic="/joint_states"):
    """Return the JointState messages of `topic` as a list of dicts,
    in the order they are stored in the bag. Each dict also carries the
    bag receive time under the key "t"."""
    with open(path, "rb") as fh:
        raw = fh.read()
    magic = b"#ROSBAG V2.0\n"
    if not raw.startswith(magic):
        raise ValueError("%s is not a ROS bag v2.0 file" % path)

    conn_topics = {}
    messages = []

    def handle(header, data):
        op = header["op"][0]
        if op == 0x07:                    # connection
            (conn,) = struct.unpack("<I", header["conn"])
            conn_topics[conn] = (header["topic"].decode(),
                                 _read_fields(data)["type"].decode())
        elif op == 0x02:                  # message data
            (conn,) = struct.unpack("<I", header["conn"])
            name, mtype = conn_topics.get(conn, (None, None))
            if name == topic and mtype == "sensor_msgs/JointState":
                secs, nsecs = struct.unpack("<II", header["time"])
                msg = _decode_joint_state(data)
                msg["t"] = secs + nsecs * 1e-9
                messages.append(msg)

    for header, data in _records(raw, len(magic)):
        op = header["op"][0]
        if op == 0x05:                    # chunk
            if header["compression"] != b"none":
                raise ValueError("compressed bag chunks are not supported")
            for sub_header, sub_data in _records(data):
                handle(sub_header, sub_data)
        else:
            handle(header, data)
    return messages
