import os, math, itertools, gc
import numpy as np
from PIL import Image
import open3d as o3d
import matplotlib.pyplot as plt


def get_palette(n_classes, pil_format=True):
    """Returns the color map for visualizing the segmentation mask.
    Example:
        ```python
        palette = get_palette(n_classes, True)
        seg_mask = seg_model(image) # int, [H, W], in [0, n_classes]
        seg_img = PIL.Image.fromarray(seg_mask)
        seg_img.putpalette(palette)
        seg_img.convert("RGB").save("seg.jpg")
        ```
    Args:
        n_classes: int, number of classes
        pil_format: bool, whether in format suitable for `PIL.Image.putpalette`.
            see: https://pillow.readthedocs.io/en/stable/reference/ImagePalette.html
    Returns:
        palette: [(R_i, G_i, B_i)] if `pil_format` is False, or
            [R1, G1, B1, R2, G2, B2, ...] if `pil_format` is True
    """
    n = n_classes
    palette = [0] * (n * 3)
    for j in range(0, n):
        lab = j
        palette[j * 3 + 0] = 0
        palette[j * 3 + 1] = 0
        palette[j * 3 + 2] = 0
        i = 0
        while lab:
            palette[j * 3 + 0] |= (((lab >> 0) & 1) << (7 - i))
            palette[j * 3 + 1] |= (((lab >> 1) & 1) << (7 - i))
            palette[j * 3 + 2] |= (((lab >> 2) & 1) << (7 - i))
            i += 1
            lab >>= 3

    if pil_format:
        return palette

    res = []
    for i in range(0, len(palette), 3):
        res.append(tuple(palette[i: i+3]))
    return res


def color_seg(label, n_classes=0, palette=[]):
    """put colour on the segmentation mask
    Input:
        label: [H, W], int numpy.ndarray
        n_classes: int = 0, num of classes (including background), inferred from `label` if not provided.
        palette: List[RGB] = [], PIL-format palette, use this if provided, else use generated one.
    Output:
        label_rgb: [H, W, 3], PIL.Image
    """
    if n_classes < 1:
        n_classes = math.ceil(np.max(label)) + 1
    label_rgb = Image.fromarray(label.astype(np.int32)).convert("L")
    if len(palette) > 0:
        assert len(palette) >= 3 * n_classes # RGB for each class
    else:
        palette = get_palette(n_classes)
    label_rgb.putpalette(palette)
    return label_rgb.convert("RGB")


def blend_seg(image, label, n_classes=0, alpha=0.7, rescale=False, transparent_ids=[], palette=[], save_file=""):
    """blend image & pixel-level label/prediction
    Input:
        image: [H, W] or [H, W, C], int numpy.ndarray, in [0, 255]
        label: [H, W], int numpy.ndarray
        n_classes: int = 0, num of classes (including background), inferred from `label` if not provided.
        alpha: float = 0.7, in (0, 1)
        rescale: bool = False, normalise & scale image to [0, 255] if True.
        transparent_ids: List[int] = [], don't blend pixels with these label IDs, use original image pixel instead.
        palette: List[RGB] = [], PIL-format palette, use this if provided, else use generated one.
        save_file: str, path to save the blended image
    Output:
        blended_image: PIL.Image
    """
    if rescale:
        denom = image.max() - image.min()
        if 0 != denom:
            image = (image - image.min()) / denom * 255

        image = np.clip(image, 0, 255).astype(np.uint8)

    img_pil = Image.fromarray(image).convert("RGB")
    lab_pil = color_seg(label, n_classes, palette)
    blended_image = Image.blend(img_pil, lab_pil, alpha)
    if len(transparent_ids) > 0:
        blended_image = Image.fromarray(np.where(
            np.isin(label, transparent_ids)[:, :, np.newaxis],
            np.asarray(img_pil),
            np.asarray(blended_image)
        ))

    if save_file:
        os.makedirs(os.path.dirname(save_file) or '.', exist_ok=True)
        blended_image.save(save_file)

    return blended_image


def show_nii(nii_file):
    """show medical volume in .nii/.nii.gz format
    Input:
        nii_file: str, path to .nii/.nii.gz file
    """
    if not os.path.isfile(nii_file):
        print("No such file:", nii_file)
        return
    import nibabel as nib
    from nibabel.viewers import OrthoSlicer3D
    img = nib.load(nii_file)
    OrthoSlicer3D(img.dataobj).show()


def compact_factor(n, scale=(1, 1), exact=False, descending=False):
    """find (m1, m2) so that m1 * m2 >= n and m1 * s1 + m2 * s2 is minimized
    Scenario: arranging n images with resolutions HxW in a compact 2D grid of
        nr rows and nc columns:
        ```
        nr, nc = compact_factor(n, scale=(H, W), exact=False)
        ```
    Args:
        n: int, the number to factorise
        scale: float[2] = (1, 1), scale factor for m1 and m2
        exact: bool = False, enforce m1 * m2 = n or not
        descending: bool = False, prioritise m1 >= m2 or not
    Returns:
        (m1, m2): int, factors of n
    """
    if 1 == n:
        return 1, 1

    if descending:
        # transpose temporarily
        scale = (scale[1], scale[0])

    # factorise: prioritise m1 <= m2
    m1, m2 = 1, n
    min_peri = m1 * scale[0] + m2 * scale[1] # 1 row
    for r in range(2, n + 1):
        if exact and n % r != 0:
            continue
        c = math.ceil(n / r)
        assert r * c >= n and r * (c - 1) <= n
        peri = r * scale[0] + c * scale[1]
        if peri < min_peri:
            m1, m2, min_peri = r, c, peri

    if descending:
        # transpose back
        m1, m2 = m2, m1

    assert m1 * m2 >= n
    return m1, m2


def compact_image_grid(image_list, exact=False, high_first=False):
    """adaptively arrange images in a compactest 2D grid (for better visualisation)
    Input:
        image_list: list of images in format of [h, w] or [h, w, c] numpy.ndarray
        exact: bool, subjest to #grids = #images or not.
            If False, #grids > #images may happen for a more compact view.
        high_first: bool = True, if two layouts have the same compatness, high triumph wide
    Output:
        grid: [H, W] or [H, W, c], compiled images
    """
    n = len(image_list)
    if 1 == n:
        return image_list[0]

    # max image resolution
    max_h, max_w = 0, 0
    for im in image_list:
        h, w = im.shape[:2]
        max_h = max(max_h, h)
        max_w = max(max_w, w)

    nr, nc = compact_factor(n, scale=(max_h, max_w), exact=exact, descending=high_first)
    grid_shape = (nr * max_h, nc * max_w) + image_list[0].shape[2:]
    grid = np.zeros(grid_shape, dtype=image_list[0].dtype)
    for i, img in enumerate(image_list):
        r, c = i // nc, i % nc
        h, w = img.shape[:2]
        grid[r*max_h: r*max_h+h, c*max_w: c*max_w+w] = img

    return grid


def show_ply(ply_file):
    """show .ply file with open3d"""
    if not os.path.isfile(ply_file):
        print("No such file:", ply_file)
        return

    import open3d as o3d
    pcd = o3d.io.read_point_cloud(ply_file)
    o3d.visualization.draw_geometries([pcd])


def vis_pc(points, colors=None, window_name="Open3D"):
    """visualise 1 point cloud
    Args:
        points: int|float[n, 3], numpy.ndarray, coordinates
        colors: float[n, 3] = None, within [0, 1], numpy.ndarray, normalised RGB for each point
        window_name: str = "Open3D"
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        assert colors.shape[0] == points.shape[0] and 3 == colors.shape[1]
        assert -0.01 < colors.min() and colors.max() < 1.01, \
            "Wrong colour range: expected to be within [0, 1], but got [{}, {}]".format(colors.min(), colors.max())
        pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))

    o3d.visualization.draw_geometries([pcd], window_name=window_name)


def vis_pc_label(points, label, n_classes=0, palette=None, window_name="Open3D"):
    """visualise 1 point cloud, colouring with label or prediction
    Args:
        points: int|float[n, 3], numpy.ndarray
        label: int[n]
        n_classes: int = 0
        palette: int[m, 3] = None, m >= n_classes
        window_name: str = "Open3D"
    """
    assert len(label) == points.shape[0]
    label = np.asarray(label)
    if n_classes < 1:
        n_classes = int(label.max()) + 1
    if palette is None:
        palette = np.asarray(get_palette(n_classes, False))
    elif not isinstance(palette, np.ndarray):
        palette = np.asarray(palette)
    assert palette.shape[0] >= n_classes, "Palette ({}) too small for {} classes".format(palette.shape, n_classes)
    assert 2 == palette.ndim and 3 == palette.shape[1], "Wrong palette shape: expect [m, 3], got {}".format(palette.shape)
    colors = np.asarray([palette[c] for c in label])
    colors = colors.astype(np.float32) / 255
    vis_pc(points, colors, window_name)


def vis_pc_gray(points, norm_gray, c_high=(0, 0, 0), c_low=(255, 255, 255), window_name="Open3D"):
    """visualise 1 point cloud with gray scale colouring
    Args:
        points: int|float[n, 3], numpy.ndarray
        norm_gray: float[n] within [0, 1], normalised intensity
        c_high: int[3] = [0, 0, 0], in {0, ..., 255}, RGB when intensity is highest
        c_low: int[3] = [255, 255, 255], in {0, ..., 255}, RGB when intensity is lowest
        window_name: str = "Open3D"
    """
    assert any(h != l for h, l in zip(c_high, c_low))
    assert 3 == len(c_high) and all(0 <= c <= 255 for c in c_high)
    assert 3 == len(c_low) and all(0 <= c <= 255 for c in c_low)
    assert len(norm_gray) == points.shape[0]
    norm_gray = np.clip(np.asarray(norm_gray, dtype=np.float32), 0, 1)[:, np.newaxis] # [n, 1]
    c_high = np.clip(np.asarray(c_high, dtype=np.float32) / 255, 0, 1)[np.newaxis, :] # [1, 3]
    c_low = np.clip(np.asarray(c_low, dtype=np.float32) / 255, 0, 1)[np.newaxis, :] # [1, 3]
    colors = c_low + norm_gray * (c_high - c_low)
    vis_pc(points, colors, window_name)


def vis_pc_pv(points, colors=None, alpha=None, alpha_threshold=-1, point_size=5.0, window_name="PyVista"):
    """Visualise one point cloud with PyVista and true point-wise opacity.

    Args:
        points: (int|float)[n, 3], coordinates.
        colors: float[n, 3] = None, normalised RGB, clipped to [0, 1].
            None uses uniform gray (0.5, 0.5, 0.5).
        window_name: str = "PyVista", window title.
        alpha: float|float[n]|float[n, 1] = None, opacity, clipped to [0, 1].
            None means fully opaque; 0 is invisible and 1 is opaque.
        alpha_threshold: float = -1, disables filtering when -1. Otherwise
            must be in [0, 1]; only points with alpha > this value are shown.
        point_size: float = 5.0, positive point size in screen units.

    Empty clouds, including those emptied by filtering, return without opening
    a window. Invalid shapes or non-finite values raise ValueError. Inputs are
    not modified.
    """
    import pyvista as pv

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape [n, 3], got {}".format(points.shape))
    if not np.isfinite(points).all():
        raise ValueError("Points must contain only finite coordinates")

    n_points = points.shape[0]
    if colors is None:
        colors = np.full((n_points, 3), 0.5, dtype=np.float32)
    else:
        colors = np.asarray(colors, dtype=np.float32)
        if colors.shape != points.shape:
            raise ValueError("Colors must have shape {}, got {}".format(points.shape, colors.shape))
        if not np.isfinite(colors).all():
            raise ValueError("Colors must contain only finite values")
        colors = np.clip(colors, 0, 1)

    alpha = np.asarray(1.0 if alpha is None else alpha, dtype=np.float32)
    if alpha.ndim == 0:
        alpha = np.full(n_points, alpha.item(), dtype=np.float32)
    elif alpha.shape == (n_points,) or alpha.shape == (n_points, 1):
        alpha = alpha.reshape(n_points)
    else:
        raise ValueError("Alpha must be a scalar or have shape [n] or [n, 1], got {}".format(alpha.shape))
    if not np.isfinite(alpha).all():
        raise ValueError("Alpha must contain only finite values")
    alpha = np.clip(alpha, 0, 1)

    alpha_threshold = float(alpha_threshold)
    if alpha_threshold != -1 and not 0 <= alpha_threshold <= 1:
        raise ValueError("Alpha threshold must be -1 or within [0, 1]")
    point_size = float(point_size)
    if not np.isfinite(point_size) or point_size <= 0:
        raise ValueError("Point size must be finite and positive")

    if alpha_threshold >= 0:
        mask = alpha > alpha_threshold
        points, colors, alpha = points[mask], colors[mask], alpha[mask]
    if points.shape[0] == 0:
        return

    # Keep RGB independent of alpha: the fourth channel controls transparency.
    rgba = np.rint(np.column_stack((colors, alpha)) * 255).astype(np.uint8)

    plotter = pv.Plotter(title=window_name)
    try:
        plotter.add_points(
            points, scalars=rgba, rgb=True, point_size=point_size,
            lighting=False, show_scalar_bar=False,
        )
        plotter.show(auto_close=False)
    finally:
        plotter.close()


def vis_pc_label_pv(
    points, label, n_classes=0, palette=None, alpha=None, alpha_threshold=-1,
    point_size=5.0, window_name="PyVista",
):
    """Visualise a labelled point cloud with PyVista and true opacity.

    Args:
        points: (int|float)[n, 3], coordinates.
        label: int[n], non-negative class IDs.
        n_classes: int = 0, inferred from label when less than 1.
        palette: int[m, 3] = None, RGB values in [0, 255], m >= n_classes.
            None uses get_palette.
        alpha: float|float[n]|float[n, 1] = None, opacity, clipped to [0, 1].
            None means fully opaque.
        alpha_threshold: float = -1, disables filtering when -1. Otherwise
            must be in [0, 1]; only points with alpha > this value are shown.
        point_size: float = 5.0, positive point size in screen units.
        window_name: str = "PyVista", window title.

    Colour mapping is independent of alpha. Rendering, alpha validation and
    filtering are handled by vis_pc_pv. Inputs are not modified.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape [n, 3], got {}".format(points.shape))
    label = np.asarray(label)
    if label.shape != (points.shape[0],):
        raise ValueError("Label must have shape [n], got {}".format(label.shape))
    if label.size and (not np.issubdtype(label.dtype, np.integer) or np.any(label < 0)):
        raise ValueError("Label must contain non-negative integer class IDs")
    if not isinstance(n_classes, (int, np.integer)):
        raise ValueError("Number of classes must be an integer")
    if n_classes < 1:
        n_classes = int(label.max()) + 1 if label.size else 0
    if label.size and label.max() >= n_classes:
        raise ValueError("Label contains a class ID outside [0, n_classes)")

    if palette is None:
        palette = np.asarray(get_palette(n_classes, False), dtype=np.float32).reshape(n_classes, 3)
    else:
        palette = np.asarray(palette, dtype=np.float32)
    if palette.ndim != 2 or palette.shape[1] != 3 or palette.shape[0] < n_classes:
        raise ValueError("Palette must have shape [m, 3] with m >= n_classes, got {}".format(palette.shape))
    if not np.isfinite(palette).all() or np.any((palette < 0) | (palette > 255)):
        raise ValueError("Palette RGB values must be finite and within [0, 255]")
    colors = palette[label.astype(np.intp)] / 255

    vis_pc_pv(
        points, colors, alpha=alpha, alpha_threshold=alpha_threshold,
        point_size=point_size, window_name=window_name,
    )


def vis_pc_gray_pv(
    points, norm_gray, c_high=(0, 0, 0), c_low=(255, 255, 255),
    alpha=None, alpha_threshold=-1, point_size=5.0, window_name="PyVista",
):
    """Visualise point intensities with PyVista and true opacity.

    Args:
        points: (int|float)[n, 3], coordinates.
        norm_gray: float[n], normalised intensity, clipped to [0, 1].
        c_high: int[3] = (0, 0, 0), RGB at intensity 1, in [0, 255].
        c_low: int[3] = (255, 255, 255), RGB at intensity 0, in [0, 255].
        alpha: float|float[n]|float[n, 1] = None, opacity, clipped to [0, 1].
            None means fully opaque.
        alpha_threshold: float = -1, disables filtering when -1. Otherwise
            must be in [0, 1]; only points with alpha > this value are shown.
        point_size: float = 5.0, positive point size in screen units.
        window_name: str = "PyVista", window title.

    Colours interpolate linearly from c_low to c_high, independently of alpha.
    Rendering, alpha validation and filtering are handled by vis_pc_pv. Inputs
    are not modified.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape [n, 3], got {}".format(points.shape))
    norm_gray = np.asarray(norm_gray, dtype=np.float32)
    if norm_gray.shape != (points.shape[0],):
        raise ValueError("Intensity must have shape [n], got {}".format(norm_gray.shape))
    if not np.isfinite(norm_gray).all():
        raise ValueError("Intensity must contain only finite values")
    c_high = np.asarray(c_high, dtype=np.float32)
    c_low = np.asarray(c_low, dtype=np.float32)
    for name, color in (("c_high", c_high), ("c_low", c_low)):
        if color.shape != (3,):
            raise ValueError("{} must have shape [3], got {}".format(name, color.shape))
        if not np.isfinite(color).all() or np.any((color < 0) | (color > 255)):
            raise ValueError("{} RGB values must be finite and within [0, 255]".format(name))
    if np.array_equal(c_high, c_low):
        raise ValueError("c_high and c_low must be different colours")
    norm_gray = np.clip(norm_gray, 0, 1)[:, np.newaxis]
    colors = (c_low + norm_gray * (c_high - c_low)) / 255

    vis_pc_pv(
        points, colors, alpha=alpha, alpha_threshold=alpha_threshold,
        point_size=point_size, window_name=window_name,
    )


def vis_voxgrid_label(
    voxgrid, vol_cmap="bone", opacity=[0, 0.05, 0.06, 0.07, 0.08], clim=[200, 1500], scalar_bar=False,
    label=None, n_classes=0, palette=None, ignore_ids=[],
    window_name="PyVista", legend=False,
):
    """Visualise 3D voxel grid, colouring with label/prediction/error map
    Args:
        voxgrid: float[H, W, L], numpy.ndarray, voxel grid to visualise as volume
        vol_cmap: str = "bone", colormap for visualising the voxel grid
            See https://docs.pyvista.org/plotting/scalar_bars_and_color_maps.html#colormaps
        opacity: List[float] = [0, 0.05, 0.06, 0.07, 0.08], in [0, 1], opacity for different intensity of the voxel grid.
        clim: List[float] = [200, 1500], intensity range for visualising the voxel grid, values outside this range will be clipped to the nearest limit.
        scalar_bar: bool = False, whether to display the intensity colour bar of the voxel grid.
        label: int[H, W, L] = None, numpy.ndarray, voxel-wise label/prediction/error map, for colouring objects of interest
        n_classes: int = 0, number of classes (including background), inferred from `label` if not provided.
        palette: int[m, 3] = None, m >= n_classes, RGB colour
        ignore_ids: List[int] = [], label IDs to ignore when visualising, e.g. background or uncertain classes
        window_name: str = "PyVista"
        legend: bool = False, whether to display a legend mapping each label ID to its colour.
    """
    import pyvista as pv
    if label is not None:
        assert voxgrid.shape == label.shape, "Shape mismatch: voxgrid {} vs label {}".format(voxgrid.shape, label.shape)
        if n_classes < 1:
            n_classes = int(label.max()) + 1
        if palette is None:
            palette = get_palette(n_classes, pil_format=False) # [c, 3]
        if ignore_ids is None:
            ignore_ids = []
        if isinstance(ignore_ids, int):
            ignore_ids = [ignore_ids]

    plotter = pv.Plotter(title=window_name)
    grid = pv.ImageData(dimensions=voxgrid.shape)
    grid.point_data["values"] = voxgrid.flatten(order="F")
    plotter.add_volume(grid, cmap=vol_cmap, opacity=opacity, clim=clim, show_scalar_bar=scalar_bar)

    if label is not None:
        for cid in range(n_classes):
            if cid in ignore_ids:
                continue

            mask = (label == cid).astype(float)
            cls_grid = pv.ImageData(dimensions=label.shape)
            cls_grid.point_data["values"] = mask.flatten(order="F")
            mesh = cls_grid.contour(isosurfaces=[0.5])
            if mesh.n_points > 0:
                # mesh = mesh.smooth(n_iter=50)
                color = palette[cid][:3]
                plotter.add_mesh(mesh, color=color, opacity=0.9, label=str(cid))

        if legend:
            plotter.add_legend(size=(0.15, 0.4))

    plotter.show()

    # `plotter` is held by pyvista's global plotter registry, so without an
    # explicit close its __del__ runs at interpreter shutdown, after pyvista's
    # modules are torn down, and spams "Exception ignored in: ... __del__".
    # The grids/meshes are locals and are released when this function returns.
    plotter.close()
    gc.collect()


def bbox3d_points(point1, point2):
    """Generate all integer positions (xyz) of a 3D bounding-box defined by its two diagonal points.
    Input:
        point1: List or tuple [x1, y1, z1] representing one diagonal corner.
        point2: List or tuple [x2, y2, z2] representing the opposite diagonal corner.
    Output:
        return: int[n, 3]
    """
    # Get min/max values
    x_min, x_max = min(point1[0], point2[0]), max(point1[0], point2[0])
    y_min, y_max = min(point1[1], point2[1]), max(point1[1], point2[1])
    z_min, z_max = min(point1[2], point2[2]), max(point1[2], point2[2])

    # Generate 8 vertices
    vertices = list(itertools.product([x_min, x_max], [y_min, y_max], [z_min, z_max]))

    # Define edges using pairs of vertex indices
    edge_indices = np.array([
        [0, 1], [0, 2], [0, 4],
        [1, 3], [1, 5],
        [2, 3], [2, 6],
        [3, 7],
        [4, 5], [4, 6],
        [5, 7], [6, 7]
    ])

    # Store all edge points
    all_edge_points = set()

    # Generate integer points along each edge
    for edge in edge_indices:
        start, end = np.array(vertices[edge[0]]), np.array(vertices[edge[1]])
        # Get range for each coordinate axis
        x_range = np.arange(start[0], end[0] + np.sign(end[0] - start[0]), np.sign(end[0] - start[0])) if start[0] != end[0] else [start[0]]
        y_range = np.arange(start[1], end[1] + np.sign(end[1] - start[1]), np.sign(end[1] - start[1])) if start[1] != end[1] else [start[1]]
        z_range = np.arange(start[2], end[2] + np.sign(end[2] - start[2]), np.sign(end[2] - start[2])) if start[2] != end[2] else [start[2]]

        # Create points along the edge
        for x, y, z in zip(
            np.broadcast_to(x_range, max(len(x_range), len(y_range), len(z_range))),
            np.broadcast_to(y_range, max(len(x_range), len(y_range), len(z_range))),
            np.broadcast_to(z_range, max(len(x_range), len(y_range), len(z_range)))
        ):
            all_edge_points.add((x, y, z))

    return np.array(list(all_edge_points))


def vis_confusion_matrix(conf_matrix, classes_name, save_file, title='Normalized Confusion Matrix Heatmap'):
    import seaborn as sns
    nc = len(classes_name)
    fig, ax = plt.subplots(figsize=(nc + 4, nc + 4))

    # Plot heatmap
    fmt = ".2f" if np.issubdtype(conf_matrix.dtype, np.floating) else "d"
    sns.heatmap(conf_matrix, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=classes_name, yticklabels=classes_name,
                square=True, cbar=False, ax=ax)

    for i in range(conf_matrix.shape[0]):
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor='red', lw=2))

    # Labels and title
    ax.set_xlabel('Prediction')
    ax.set_ylabel('Label')
    ax.set_title(title)

    # Adjust layout
    plt.tight_layout()

    # Save figure with transparent background
    plt.savefig(save_file, pad_inches=0.0, bbox_inches='tight')#, transparent=True)
    plt.close(fig)


if "__main__" == __name__:
    nc, sz = 24, 17
    palette = get_palette(nc, False)
    print(palette)
    img = np.zeros((sz, nc * sz, 3), dtype=np.uint8)
    for c, p in enumerate(palette):
        img[:, c*sz: (c+1)*sz] = p
    Image.fromarray(img).save("palette.jpg")

    img = np.load("mr_train_1014_image_63.npy")
    lab = np.load("mr_train_1014_label_63.npy")
    img = (img - img.min()) / (img.max() - img.min()) * 255 # normalisation
    img = img.astype(np.uint8)
    blend_seg(img, lab, save_file="blend.png")

    show_nii("sub-verse004_seg-vert_msk.nii.gz")

    p = os.path.expanduser(r"~\Pictures\wallpaper")
    img_list = []
    for i, f in enumerate(os.listdir(p)):
        img = np.asarray(Image.open(os.path.join(p, f)).resize((224, 224)))
        if img.ndim < 3: continue
        img_list.append(img[:, :, :3])
        if len(img_list) >= 17: break
    Image.fromarray(compact_image_grid(img_list, False)).save("grid.png")
    Image.fromarray(compact_image_grid(img_list, True)).save("grid-exact.png")

    show_ply(r"C:\Users\24647087\OneDrive - UTS\Desktop\test\ptcloud\pred-507-err.ply")
