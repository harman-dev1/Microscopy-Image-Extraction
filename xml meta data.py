import struct
import os

def extract_xml_from_chunk(chunk_data):
    start_tag_utf8 = b'<?xml version="1.0" encoding="UTF-8"?>'
    start_tag_ascii = b'<?xml version="1.0" encoding="ASCII"?>'

    start = chunk_data.find(start_tag_utf8)
    if start == -1:
        start = chunk_data.find(start_tag_ascii)
    if start == -1:
        return None

    xml_bytes = chunk_data[start:]
    end = xml_bytes.rfind(b'>') + 1
    return xml_bytes[:end]

def print_metadata_from_oir(oir_path):
    with open(oir_path, 'rb') as f:
        data = f.read()

    if not data.startswith(b'OLYMPUSRAWFORMAT'):
        print(f"{oir_path} is not a valid OIR file")
        return

    p = 96
    found_metadata = False
    while p + 8 < len(data):
        chunk_size, chunk_type = struct.unpack('<II', data[p:p+8])
        p += 8
        chunk_data = data[p:p + chunk_size]
        p += chunk_size

        if chunk_type == 1:  # Metadata chunk
            xml_bytes = extract_xml_from_chunk(chunk_data)
            if xml_bytes:
                print(f"\nMetadata XML found in {os.path.basename(oir_path)}:\n")
                print(xml_bytes.decode(errors='ignore'))
                found_metadata = True

    if not found_metadata:
        print(f"No metadata chunk (type=1) found in {os.path.basename(oir_path)}")

if __name__ == "__main__":
    # Replace with your actual .oir file path
    oir_file_path = "230920_1535_000_LSM3D^3D_LSM.oir"
    print_metadata_from_oir(oir_file_path)
