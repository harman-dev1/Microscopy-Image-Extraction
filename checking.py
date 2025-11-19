from PIL import Image
import numpy as np
import os

def compare_images(path_gwyddion, path_mine, diff_save_path=None):
    """
    Compare two single‐channel images (e.g. Height_Gwyddion.tif vs Height_Mine.png).
    Returns a tuple (are_identical: bool, max_abs_diff: int, rmse: float).
    If diff_save_path is provided, writes an absolute‐difference image there.
    """
    # 1) Load both images
    im_g = Image.open(path_gwyddion)
    im_m = Image.open(path_mine)

    # 2) Convert to NumPy arrays (grayscale or RGB)
    arr_g = np.array(im_g)
    arr_m = np.array(im_m)

    if arr_g.shape != arr_m.shape:
        raise ValueError(f"Shape mismatch: Gwyddion image is {arr_g.shape}, mine is {arr_m.shape}.")

    # 3) If Gwyddion’s is 16‐bit but yours is 8‐bit, you might want to rescale:
    #    For example, if arr_g.dtype == np.uint16 and arr_m.dtype == np.uint8:
    #    arr_g8 = (arr_g // 256).astype(np.uint8)
    #    arr_m8 = arr_m
    #    Then compare arr_g8 vs arr_m8.  If both are already the same dtype, skip this step.
    #
    #    Below code assumes both are uint8 or both are uint16. If not, cast to a common type:
    if arr_g.dtype != arr_m.dtype:
        # Convert both to int32 for comparison
        arr_g = arr_g.astype(np.int32)
        arr_m = arr_m.astype(np.int32)

    # 4) Compute pixel‐wise absolute difference
    diff = np.abs(arr_g.astype(np.int32) - arr_m.astype(np.int32))
    max_abs_diff = int(diff.max())
    mse = float(np.mean((arr_g.astype(np.float64) - arr_m.astype(np.float64))**2))
    rmse = float(np.sqrt(mse))

    are_identical = (max_abs_diff == 0)

    # 5) Optionally write out a difference image (as 8-bit) so you can visualize where it differs
    if (diff_save_path is not None) and (max_abs_diff > 0):
        # Normalize diff to 0–255 range for saving
        # If dtype is bigger than 8‐bit, you might need to scale differently.
        if diff.dtype == np.uint16 or diff.max() > 255:
            # Scale linearly to [0,255]
            diff_norm = (diff.astype(np.float32) / diff.max() * 255.0).astype(np.uint8)
        else:
            diff_norm = diff.astype(np.uint8)

        # If the image is RGB, you could combine the three channels (e.g., take max across channels).
        if diff_norm.ndim == 3:
            # Collapse to a single‐channel diff for display
            diff_gray = np.max(diff_norm, axis=2).astype(np.uint8)
            diff_img = Image.fromarray(diff_gray, mode='L')
        else:
            diff_img = Image.fromarray(diff_norm, mode='L')
        diff_img.save(diff_save_path)

    return are_identical, max_abs_diff, rmse

if __name__ == "__main__":
    # Example usage: compare all five channels in a folder
    base_gw = "./gwyddion_exports"
    base_mine = "./mine_exports"
    os.makedirs("diffs", exist_ok=True)

    channels = ["Intensity", "Height", "Red", "Green", "Blue"]
    for ch in channels:
        gw_path = os.path.join(base_gw, f"{ch}_Gwyddion.tif")
        my_path = os.path.join(base_mine, f"{ch}_Mine.png")
        diff_path = os.path.join("diffs", f"{ch}_diff.png")

        identical, maxdiff, rmse = compare_images(gw_path, my_path, diff_save_path=diff_path)
        if identical:
            print(f"[✓] {ch}: images are identical (max_diff=0, rmse=0).")
        else:
            print(f"[✗] {ch}: max_diff={maxdiff}, RMSE={rmse:.2f}.  Diff saved to {diff_path}.")
