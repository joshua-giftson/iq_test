from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import shutil

DEFAULT_PHI_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "StationName",
    "ReferringPhysicianName",
    "OperatorsName",
    "PhysiciansOfRecord",
)

def list_image_set_names(project_path: Path, prefix: str = "Image set") -> list[str]:
    """Returns sorted names of image-set directories inside project_path."""
    if not project_path.is_dir():
        return []
    return sorted(
        p.name
        for p in project_path.iterdir()
        if p.is_dir() and p.name.startswith(prefix)
    )


def delete_image_set_dir(project_path: Path, set_name: str, prefix: str = "Image set") -> Path:
    """Safely deletes an image-set folder inside project_path and returns its path."""
    root = project_path.resolve()
    target = (root / set_name).resolve()

    # Guard against path traversal and accidental deletion outside the project root
    if target == root or root not in target.parents:
        raise ValueError(f"Refusing to delete path outside project root: {set_name}")
    if not target.is_dir() or not target.name.startswith(prefix):
        raise ValueError(f"Invalid image set directory: {set_name}")

    shutil.rmtree(target)
    return target

def next_image_set_dir(project_path: Path, prefix: str = "Image set ") -> tuple[int, Path]:
    """Returns the next available (index, directory_path) for an image set."""
    set_idx = 1
    while True:
        candidate = project_path / f"{prefix}{set_idx}"
        if not candidate.exists():
            return set_idx, candidate
        set_idx += 1


def anonymize_and_save_dicom_files(
    file_paths: Iterable[str | Path],
    output_dir: Path,
    set_idx: int,
    phi_tags: Sequence[str] = DEFAULT_PHI_TAGS,
) -> int:
    """Anonymizes PHI tags on DICOM files and saves them into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0

    for file_path in file_paths:
        src_path = Path(file_path)
        ds = pydicom.dcmread(src_path)

        for tag in phi_tags:
            if hasattr(ds, tag):
                setattr(ds, tag, "")

        ds.PatientName = "ANONYMOUS"
        ds.PatientID = f"ANON_{set_idx:03d}_{saved_count + 1}"

        out_path = output_dir / src_path.name
        ds.save_as(out_path)
        saved_count += 1

    return saved_count

def _first_float_tag(ds: pydicom.Dataset, tag: str) -> float | None:
    if not hasattr(ds, tag):
        return None
    val = getattr(ds, tag)
    if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
        val = val[0] if len(val) > 0 else None
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_dicom_volume(directory: str | Path) -> tuple[np.ndarray | None, float | None, float | None]:
    """Loads DICOM slices into (Frames, Rows, Columns) float32 + (wc, ww) from first slice."""
    set_dir = Path(directory)
    dcm_files = sorted(f for f in set_dir.iterdir() if f.is_file())
    if not dcm_files:
        return None, None, None

    slices: list[np.ndarray] = []
    window_center: float | None = None
    window_width: float | None = None

    for idx, file_path in enumerate(dcm_files):
        try:
            ds = pydicom.dcmread(file_path)
            if not hasattr(ds, "pixel_array"):
                continue

            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            img_array = ds.pixel_array.astype(np.float32) * slope + intercept
            slices.append(img_array)

            if idx == 0:
                wc = _first_float_tag(ds, "WindowCenter")
                ww = _first_float_tag(ds, "WindowWidth")
                if wc is not None and ww is not None:
                    window_center, window_width = wc, ww
        except Exception:
            continue

    if not slices:
        return None, None, None

    volume = np.stack(slices, axis=0)
    return volume, window_center, window_width


def load_dicom(path: str | Path) -> pydicom.Dataset:
    return pydicom.dcmread(Path(path))

def extract_intensity_image(ds: pydicom.Dataset, use_voi_lut: bool = False) -> np.ndarray:
    raw = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    scaled = raw * slope + intercept
    if use_voi_lut:
        try:
            scaled = apply_voi_lut(scaled, ds).astype(np.float32)
        except Exception:
        	print('Exception in extract_intensity_image')
    return scaled


def to_stored_pixels(modified_image: np.ndarray, reference_dtype: np.dtype, ds: pydicom.Dataset) -> np.ndarray:
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    stored = (modified_image - intercept) / slope
    info = np.iinfo(reference_dtype)
    return np.clip(stored, info.min, info.max).astype(reference_dtype)


def save_modified_dicom(
    original_ds: pydicom.Dataset,
    modified_image: np.ndarray,
    output_path: str | Path,
) -> Path:
    ds_copy = original_ds.copy()
    ref_dtype = original_ds.pixel_array.dtype
    stored = to_stored_pixels(modified_image, ref_dtype, ds_copy)
    ds_copy.PixelData = stored.tobytes()
    ds_copy.Rows, ds_copy.Columns = stored.shape
    out = Path(output_path)
    ds_copy.save_as(out)
    return out


def extract_dicom_metadata(ds: pydicom.Dataset, tags: list[str] | None = None) -> dict[str, Any]:
    default_tags = [
        "PatientID",
        "Modality",
        "SeriesDescription",
        "Rows",
        "Columns",
        "RescaleSlope",
        "RescaleIntercept",
    ]
    keys = tags or default_tags
    return {k: str(getattr(ds, k, "")) for k in keys}