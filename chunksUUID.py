import zipfile
import struct

def _read_uint32_le(data: bytes, offset: int):
    val = struct.unpack_from('<I', data, offset)[0]
    return val, offset + 4

def _extract_chunks_with_size(data_bytes: bytes):
    """
    Return a list of tuples: (uuid_str, raw_data_length_in_bytes)
    for every chunk_type == 3 in a single .oir’s bytes.
    """
    if not data_bytes.startswith(b'OLYMPUSRAWFORMAT'):
        return []
    offset = 96
    total = len(data_bytes)
    results = []
    while offset + 8 <= total:
        try:
            chunk_size, offset = _read_uint32_le(data_bytes, offset)
            chunk_type, offset = _read_uint32_le(data_bytes, offset)
        except struct.error:
            break

        if chunk_type == 3:
            offset += 8  # skip 8 unknown header bytes
            uuid_size, offset = _read_uint32_le(data_bytes, offset)
            uuid_bytes = data_bytes[offset : offset + uuid_size]
            try:
                uuid_str = uuid_bytes.decode('utf-8', errors='ignore')
            except:
                uuid_str = "<decode error>"
            offset += uuid_size

            # Next is image_size, then 4 reserved bytes, then raw_bytes
            image_size, offset = _read_uint32_le(data_bytes, offset)
            offset += 4  # skip reserved bytes

            # Instead of reading raw_pixels fully, we just note its length:
            raw_len = image_size
            results.append((uuid_str, raw_len))

            # Skip over the raw bytes
            offset += image_size
        else:
            offset += chunk_size

    return results

def list_uuids_and_sizes(poir_path: str):
    import os
    if not os.path.isfile(poir_path):
        print(f"No such file: {poir_path}")
        return

    try:
        zf = zipfile.ZipFile(poir_path, 'r')
    except zipfile.BadZipFile:
        print(f"Not a valid ZIP: {poir_path}")
        return

    print(f"Inspecting POIR: {poir_path}\n")
    for oir_name in zf.namelist():
        if not oir_name.lower().endswith('.oir'):
            continue
        raw = zf.read(oir_name)
        uuid_info = _extract_chunks_with_size(raw)
        print(f"--- {oir_name} ({len(uuid_info)} image chunks) ---")
        for idx, (u, length_bytes) in enumerate(uuid_info):
            size_mb = length_bytes / (1024 * 1024)
            snippet = (u if len(u) < 60 else u[:57] + '…')
            print(f"  #{idx+1:02d}: UUID = {snippet!r}  →  {size_mb:.2f} MB ({length_bytes} bytes)")
        print()
    # Given uuid_info = [ (uuid_str, raw_len_bytes), ... ] for a single .oir:
        big_chunks = [
            (uuid_str, raw_len_bytes) 
            for (uuid_str, raw_len_bytes) in uuid_info
            if raw_len_bytes >= 1 * 1024 * 1024   # anything ≥ 1 MiB
]

        for uuid_str, raw_len_bytes in big_chunks:
            size_mb = raw_len_bytes / (1024 * 1024)
            print(f"UUID {uuid_str!r} is {size_mb:.2f} MB")

    zf.close()

if __name__ == "__main__":
    list_uuids_and_sizes("example.zip")

#---------------
import zipfile
import struct
import numpy as np
import os
import math
from PIL import Image

def _read_uint32_le(data: bytes, offset: int):
    """Read a 32-bit little-endian unsigned int from data at offset."""
    val = struct.unpack_from('<I', data, offset)[0]
    return val, offset + 4

def _extract_image_chunks(data_bytes: bytes):
    """
    Return a list of dicts for every chunk_type == 3 in a single .oir’s bytes:
      [ { 'uuid': <string>, 'raw': <bytes> }, ... ]
    """
    if not data_bytes.startswith(b'OLYMPUSRAWFORMAT'):
        return []
    offset = 96
    total = len(data_bytes)
    results = []

    while offset + 8 <= total:
        try:
            chunk_size, offset = _read_uint32_le(data_bytes, offset)
            chunk_type, offset = _read_uint32_le(data_bytes, offset)
        except struct.error:
            break

        if chunk_type == 3:
            offset += 8  # skip 8 unknown header bytes
            uuid_size, offset = _read_uint32_le(data_bytes, offset)
            uuid_bytes = data_bytes[offset : offset + uuid_size]
            try:
                uuid_str = uuid_bytes.decode('utf-8', errors='ignore')
            except:
                uuid_str = "<decode error>"
            offset += uuid_size

            image_size, offset = _read_uint32_le(data_bytes, offset)
            offset += 4  # skip reserved bytes

            raw_pixels = data_bytes[offset : offset + image_size]
            offset += image_size

            results.append({'uuid': uuid_str, 'raw': raw_pixels})
        else:
            offset += chunk_size

    return results

def _infer_square_side(length: int):
    """
    Given the length of raw pixel bytes, attempt to find a square side:
      - If length == width*height, then dtype=uint8 => side = sqrt(length)
      - If length == 2*(width*height), then dtype=uint16 => side = sqrt(length/2)
    Returns (side, dtype) or raises ValueError.
    """
    # Try uint16 path:
    if length % 2 == 0:
        pixel_count_16 = length // 2
        side16 = int(math.isqrt(pixel_count_16))
        if side16 * side16 == pixel_count_16:
            return side16, np.uint16

    # Try uint8 path:
    side8 = int(math.isqrt(length))
    if side8 * side8 == length:
        return side8, np.uint8

    raise ValueError(f"Cannot infer a square side from length {length} bytes.")

def _raw_to_image(raw_bytes: bytes):
    """
    Convert raw pixel bytes (uint8 or uint16) into a PIL Image (grayscale).
    We infer (width, height) as a square. If dtype=uint16, downscale //256→uint8.
    """
    length = len(raw_bytes)
    side, dtype = _infer_square_side(length)

    arr = np.frombuffer(raw_bytes, dtype=dtype).reshape((side, side))
    if dtype == np.uint16:
        arr = (arr // 256).astype(np.uint8)
    return Image.fromarray(arr)  # grayscale PIL Image

def show_big_chunks(poir_path: str, save_to_disk: bool = False, output_dir: str = None):
    """
    For each .oir inside poir_path, find all type=3 chunks whose raw pixel length ≥ 1 MiB,
    convert them into PIL images, and show them. Optionally save each to disk under output_dir.
    """
    if not os.path.isfile(poir_path):
        print(f"No such file: {poir_path}")
        return

    try:
        zf = zipfile.ZipFile(poir_path, 'r')
    except zipfile.BadZipFile:
        print(f"Not a valid ZIP: {poir_path}")
        return

    print(f"Inspecting POIR: {poir_path}\n")

    if save_to_disk and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for oir_name in zf.namelist():
        if not oir_name.lower().endswith('.oir'):
            continue

        print(f"--- {oir_name} ---")
        raw_bytes = zf.read(oir_name)
        chunks = _extract_image_chunks(raw_bytes)

        # Filter only those ≥ 1 MiB
        big_chunks = [c for c in chunks if len(c['raw']) >= 1 * 1024 * 1024]

        if not big_chunks:
            print("  (No chunks ≥ 1 MiB in this OIR.)\n")
            continue

        for idx, chunk in enumerate(big_chunks, start=1):
            uuid_str = chunk['uuid']
            raw_bytes = chunk['raw']
            length = len(raw_bytes)
            size_mb = length / (1024 * 1024)

            print(f"  #{idx:02d}: UUID = {uuid_str!r}  →  {size_mb:.2f} MB")

            try:
                img = _raw_to_image(raw_bytes)
            except Exception as e:
                print(f"    [!] Failed to convert raw → image: {e}")
                continue

            # Show the image (this will pop up a window in most environments)
            img.show(title=f"{oir_name} :: {uuid_str[:8]}…")

            # Optionally save to disk
            if save_to_disk:
                base = os.path.splitext(os.path.basename(poir_path))[0]
                # Build a safe filename: <base>_<OIRname>_chunk<idx>.png
                sanitized = oir_name.replace('/', '_').replace('\\', '_')
                fname = f"{base}_{sanitized}_chunk{idx}.png"
                outpath = os.path.join(output_dir, fname) if output_dir else fname
                img.save(outpath)
                print(f"    Saved as: {outpath}")

        print()

    zf.close()


if __name__ == "__main__":
    # Example usage:
    #  - Show big chunks in example.zip; do not save them
    show_big_chunks("example.zip", save_to_disk=False)

    # If you want to save each big channel to a folder named "output_images":
    # show_big_chunks("example.zip", save_to_disk=True, output_dir="output_images")



#------------------code for not saqure images------------------#
import zipfile
import struct
import numpy as np
import os
import math
from PIL import Image

def _read_uint32_le(data: bytes, offset: int):
    """Read a 32-bit little-endian unsigned int from data at offset."""
    val = struct.unpack_from('<I', data, offset)[0]
    return val, offset + 4

def _extract_image_chunks(data_bytes: bytes):
    """
    Return a list of dicts for every chunk_type == 3 in a single .oir’s bytes:
      [ { 'uuid': <string>, 'raw': <bytes> }, ... ]
    """
    if not data_bytes.startswith(b'OLYMPUSRAWFORMAT'):
        return []
    offset = 96
    total = len(data_bytes)
    results = []

    while offset + 8 <= total:
        try:
            chunk_size, offset = _read_uint32_le(data_bytes, offset)
            chunk_type, offset = _read_uint32_le(data_bytes, offset)
        except struct.error:
            break

        if chunk_type == 3:
            # Skip 8 unknown header bytes
            offset += 8

            # Read UUID string
            uuid_size, offset = _read_uint32_le(data_bytes, offset)
            uuid_bytes = data_bytes[offset : offset + uuid_size]
            try:
                uuid_str = uuid_bytes.decode('utf-8', errors='ignore')
            except:
                uuid_str = "<decode error>"
            offset += uuid_size

            # Read image_size and skip reserved bytes
            image_size, offset = _read_uint32_le(data_bytes, offset)
            offset += 4  # skip 4 reserved bytes

            # Extract raw pixel buffer
            raw_pixels = data_bytes[offset : offset + image_size]
            offset += image_size

            results.append({'uuid': uuid_str, 'raw': raw_pixels})
        else:
            offset += chunk_size

    return results

def _infer_square_side(length: int):
    """
    Attempt to find a square side (for perfect-square image) from raw-byte length:
      - If length == w*h, dtype=uint8.
      - If length == 2*(w*h), dtype=uint16.
    Returns (side, dtype) or raises ValueError.
    """
    # Try 16-bit path first
    if length % 2 == 0:
        pixel_count_16 = length // 2
        side16 = int(math.isqrt(pixel_count_16))
        if side16 * side16 == pixel_count_16:
            return side16, np.uint16

    # Try 8-bit path
    side8 = int(math.isqrt(length))
    if side8 * side8 == length:
        return side8, np.uint8

    raise ValueError(f"Not a perfect square for either 8- or 16-bit: {length} bytes.")

def possible_dims(length: int):
    """
    Return all (width, height, dtype) triples such that raw_bytes of that length
    can be reshaped to an 8-bit or 16-bit rectangle. dtype is np.uint8 or np.uint16.
    """
    candidates = []

    # 16-bit path: length == 2*w*h
    if length % 2 == 0:
        pc16 = length // 2
        for h in range(1, int(math.isqrt(pc16)) + 1):
            if pc16 % h == 0:
                w = pc16 // h
                candidates.append((w, h, np.uint16))

    # 8-bit path: length == w*h
    for h in range(1, int(math.isqrt(length)) + 1):
        if length % h == 0:
            w = length // h
            candidates.append((w, h, np.uint8))

    return candidates

def _choose_best_dims(candidates):
    """
    Pick the “most square” pair from a list of (w, h, dtype). If any (w==h) exists, use that.
    Otherwise, choose the pair minimizing |(w/h) - 1|.
    """
    # First priority: any perfect square
    for w, h, dt in candidates:
        if w == h:
            return w, h, dt

    # Else pick the one with aspect ratio closest to 1
    best = min(candidates, key=lambda x: abs((x[0] / x[1]) - 1.0))
    return best  # (w, h, dtype)

def _raw_to_image(raw_bytes: bytes):
    """
    Convert raw pixel bytes into a PIL Image (grayscale), attempting:
      1. Perfect-square inference → (side×side).
      2. If that fails, factor-search and pick the best (w×h).
    For 16-bit data, downscale //256 → uint8.
    """
    length = len(raw_bytes)

    # 1. Try fast “square” path
    try:
        side, dtype = _infer_square_side(length)
        width = height = side
    except ValueError:
        # 2. Fallback to factor search
        dims = possible_dims(length)
        if not dims:
            raise ValueError(f"Cannot factor {length} bytes into any w×h rectangle.")
        width, height, dtype = _choose_best_dims(dims)

    arr = np.frombuffer(raw_bytes, dtype=dtype).reshape((height, width))
    if dtype == np.uint16:
        arr = (arr // 256).astype(np.uint8)
    return Image.fromarray(arr)

def show_big_chunks(poir_path: str, save_to_disk: bool = False, output_dir: str = None):
    """
    For each .oir inside poir_path, find all type-3 chunks whose raw buffer can be
    interpreted as an image (square or not). Convert them to PIL Images, show them,
    and (optionally) save to output_dir.
    """
    if not os.path.isfile(poir_path):
        print(f"No such file: {poir_path}")
        return

    try:
        zf = zipfile.ZipFile(poir_path, 'r')
    except zipfile.BadZipFile:
        print(f"Not a valid ZIP: {poir_path}")
        return

    print(f"Inspecting POIR: {poir_path}\n")

    if save_to_disk and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for oir_name in zf.namelist():
        if not oir_name.lower().endswith('.oir'):
            continue

        print(f"--- {oir_name} ---")
        raw_bytes = zf.read(oir_name)
        chunks = _extract_image_chunks(raw_bytes)

        image_candidates = []
        for c in chunks:
            raw_data = c['raw']
            try:
                # Try perfect-square inference
                side, dtype = _infer_square_side(len(raw_data))
                image_candidates.append((c['uuid'], raw_data, side, side, dtype))
            except ValueError:
                # If not perfect square, try factor search
                dims = possible_dims(len(raw_data))
                if not dims:
                    continue  # skip this chunk entirely
                w, h, dtype = _choose_best_dims(dims)
                image_candidates.append((c['uuid'], raw_data, w, h, dtype))

        if not image_candidates:
            print("  (No valid image chunks found in this OIR.)\n")
            continue

        for idx, (uuid_str, raw_data, w, h, dtype) in enumerate(image_candidates, start=1):
            length = len(raw_data)
            size_mb = length / (1024 * 1024)
            depth = "16-bit" if dtype == np.uint16 else "8-bit"
            print(f"  #{idx:02d}: {w}×{h} {depth} ({size_mb:.2f} MB)  UUID={uuid_str!r}")

            try:
                img = _raw_to_image(raw_data)
            except Exception as e:
                print(f"    [!] Conversion failed: {e}")
                continue

            img.show(title=f"{oir_name} :: {uuid_str[:8]}…")

            if save_to_disk:
                base = os.path.splitext(os.path.basename(poir_path))[0]
                safe_name = oir_name.replace('/', '_').replace('\\', '_')
                depth_tag = "16bit" if dtype == np.uint16 else "8bit"
                fname = f"{base}_{safe_name}_chunk{idx}_{w}x{h}_{depth_tag}.png"
                outpath = os.path.join(output_dir or "", fname)
                img.save(outpath)
                print(f"    Saved as: {outpath}")

        print()

    zf.close()

if __name__ == "__main__":
    # Example usage: show (and not save)
    show_big_chunks("example.zip", save_to_disk=False)

    # To save each image to “output_images” instead:
    # show_big_chunks("example.zip", save_to_disk=True, output_dir="output_images")
