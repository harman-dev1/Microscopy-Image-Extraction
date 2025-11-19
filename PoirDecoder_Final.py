# Usage:
# I, H, R, G, B = Read_Poir("path_to_poir_file.zip")
# I.save("Intensity.png")
# H.save("Height.png")
# You can also save other channels like R,G and B as PNG.
# ...


import zipfile
import struct
import numpy as np
import os
import math
from xml.etree import ElementTree as ET
from PIL import Image


# Step 1: Read 4 bytes as uint32

def _read_uint32_le(data, offset):
    """Read a little-endian 32-bit integer from given offset."""
    value = struct.unpack_from('<I', data, offset)[0]
    return value, offset + 4


# Step 2: Extract XML + image data chunks
def _extract_chunks_from_oir(data):
    """Parse .oir file bytes and collect image + metadata chunks."""
    if not data.startswith(b'OLYMPUSRAWFORMAT'):
        raise ValueError("This isn't a valid OIR file.")

    offset = 96  # Skip header
    total = len(data)
    xml_chunks = []
    images = []

    while offset + 8 <= total:
        try:
            chunk_size, offset = _read_uint32_le(data, offset)
            chunk_type, offset = _read_uint32_le(data, offset)
        except struct.error:
            break  # Hit the end or corrupt data

        if chunk_type in (1, 2):  # Usually XML
            xml_data = data[offset : offset + chunk_size]
            try:
                text = xml_data.decode('utf-8', errors='ignore')
                if text.strip().startswith('<?xml'):
                    xml_chunks.append(text)
            except Exception:
                pass
            offset += chunk_size

        elif chunk_type == 3:  # Raw image buffer
            offset += 8  # skip mystery bytes
            uuid_len, offset = _read_uint32_le(data, offset)
            uuid_bytes = data[offset : offset + uuid_len]
            offset += uuid_len
            uuid = uuid_bytes.decode('utf-8', errors='ignore')

            image_size, offset = _read_uint32_le(data, offset)
            offset += 4  # reserved
            img_data = data[offset : offset + image_size]
            offset += image_size

            images.append({'uuid': uuid, 'data': img_data})
        else:
            offset += chunk_size  # skip unknown chunk

    return xml_chunks, images


# Step 3: Pull image sizes & channel UUIDs from XML
def _parse_metadata_xml(xml_list):
    for xml in xml_list:
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            continue

        width = height = None
        for elem in root.iter():
            sx, sy = elem.attrib.get('SizeX'), elem.attrib.get('SizeY')
            if sx and sy:
                try:
                    width, height = int(sx), int(sy)
                    break
                except ValueError:
                    continue
        if not width or not height:
            continue

        images = []
        for node in root.findall('.//imageDefinition'):
            uuid_elem = node.find('./uuid')
            type_elem = node.find('./imageType')
            if uuid_elem is not None and type_elem is not None:
                uuid = uuid_elem.text.strip().lower()
                channel = type_elem.text.strip().lower()
                if uuid and channel:
                    images.append((channel, uuid))
        if images:
            return width, height, images

    raise ValueError("Couldn't extract metadata from XML.")


# Step 4: Convert raw bytes to  NumPy 2D array
def _convert_raw_to_array(raw, width, height):
    length = len(raw)
    expected_8 = width * height
    expected_16 = expected_8 * 2

    if length == expected_8:
        return np.frombuffer(raw, dtype=np.uint8).reshape((height, width))
    elif length == expected_16:
        arr16 = np.frombuffer(raw, dtype=np.uint16).reshape((height, width))
        return (arr16 // 256).astype(np.uint8)
    else:
        raise ValueError(f"Raw data length {length} is unexpected.")


# Step 5: Add coloring.
def colorize_channel(arr, color):
    blank = np.zeros_like(arr, dtype=np.uint8)
    if color == 'R':
        return Image.fromarray(np.stack([arr, blank, blank], axis=-1), mode='RGB')
    elif color == 'G':
        return Image.fromarray(np.stack([blank, arr, blank], axis=-1), mode='RGB')
    elif color == 'B':
        return Image.fromarray(np.stack([blank, blank, arr], axis=-1), mode='RGB')
    else:
        raise ValueError("Color must be R, G, or B")


# Step 6: If XML fails, fallback to guess based on name
def _fallback_by_filename(name, chunks, width, height):
    name = name.upper()
    big_chunks = [c for c in chunks if len(c['data']) >= 1024 * 1024]
    result = {}

    if "LSM3D" in name:
        result['intensity'] = _convert_raw_to_array(big_chunks[0]['data'], width, height)
        result['height']    = _convert_raw_to_array(big_chunks[2]['data'], width, height)
    elif "COLOR3D" in name:
        result['red']   = _convert_raw_to_array(big_chunks[0]['data'], width, height)
        result['green'] = _convert_raw_to_array(big_chunks[1]['data'], width, height)
        result['blue']  = _convert_raw_to_array(big_chunks[2]['data'], width, height)

    return result


# Step 7: The main function — read a .poir file
def Read_Poir(path):
    """Unpacks .poir → returns five PIL Images: I, H, R, G, B."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    try:
        zipf = zipfile.ZipFile(path, 'r')
    except:
        raise ValueError("Not a valid zip archive.")

    oir_files = [f for f in zipf.namelist() if f.endswith('.oir')]
    if len(oir_files) < 2:
        raise ValueError("We expected at least two .oir files inside.")

    all_xmls = []
    chunks_by_file = {}

    for file in oir_files:
        data = zipf.read(file)
        try:
            xmls, chunks = _extract_chunks_from_oir(data)
        except Exception:
            continue
        all_xmls.extend(xmls)
        chunks_by_file[file] = chunks

    zipf.close()

    try:
        width, height, channels = _parse_metadata_xml(all_xmls)
        uuid_map = {c['uuid']: c['data'] for chunks in chunks_by_file.values() for c in chunks}

        img_arrays = {}
        for name, uuid in channels:
            raw = uuid_map.get(uuid)
            if raw:
                img_arrays[name] = _convert_raw_to_array(raw, width, height)

        missing = [c for c in ['intensity', 'height', 'red', 'green', 'blue'] if c not in img_arrays]
        if missing:
            raise Exception(f"Missing channels: {missing}")

        return (
            Image.fromarray(img_arrays['intensity']),
            Image.fromarray(img_arrays['height']),
            colorize_channel(img_arrays['red'], 'R'),
            colorize_channel(img_arrays['green'], 'G'),
            colorize_channel(img_arrays['blue'], 'B'),
        )

    except Exception as e:
        print("...")

    # Fallback if XML fails
    sample = next(iter(chunks_by_file.values()), [])
    biggest = max(sample, key=lambda c: len(c['data']))
    side = int(math.isqrt(len(biggest['data']) // 2)) or int(math.isqrt(len(biggest['data'])))

    fallback_arrays = {}
    for name, chunks in chunks_by_file.items():
        try:
            part = _fallback_by_filename(name, chunks, side, side)
            fallback_arrays.update(part)
        except:
            continue

    missing = [c for c in ['intensity', 'height', 'red', 'green', 'blue'] if c not in fallback_arrays]
    if missing:
        raise RuntimeError(f"Still missing: {missing}")

    return (
        Image.fromarray(fallback_arrays['intensity']),
        Image.fromarray(fallback_arrays['height']),
        colorize_channel(fallback_arrays['red'], 'R'),
        colorize_channel(fallback_arrays['green'], 'G'),
        colorize_channel(fallback_arrays['blue'], 'B'),
    )


# Change file name and run.
I, H, R, G, B = Read_Poir("example.zip")

I.show(title="Intensity")
H.show(title="Height")
R.show(title="Red")
G.show(title="Green")
B.show(title="Blue")

I.save("Intensity.png")
H.save("Height.png")
R.save("Red_Channel.png")
G.save("Green_Channel.png")
B.save("Blue_Channel.png")
