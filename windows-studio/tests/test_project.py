"""Project storage, stats, class editing and dataset export."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from visionstudio.core.geometry import Box
from visionstudio.core.project import Project, ProjectError


def jpeg_bytes(width: int = 96, height: int = 64, color=(40, 120, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture()
def project(tmp_path):
    return Project.create(tmp_path / "proj", "Test Project", ["object", "face"])


def test_create_and_open_project(project):
    assert project.name == "Test Project"
    assert project.classes == ["object", "face"]
    assert (project.root / "classes.txt").read_text(encoding="utf-8").split("\n")[:2] == [
        "object",
        "face",
    ]
    reopened = Project.open(project.root)
    assert reopened.name == "Test Project"


def test_create_refuses_non_empty_folder(tmp_path):
    folder = tmp_path / "busy"
    folder.mkdir()
    (folder / "x.txt").write_text("hello")
    with pytest.raises(ProjectError):
        Project.create(folder, "Nope", ["object"])


def test_open_missing_project_raises(tmp_path):
    with pytest.raises(ProjectError):
        Project.open(tmp_path / "nothing")


def test_add_images_and_stats(project):
    first = project.add_image_bytes(jpeg_bytes(), prefix="frame")
    second = project.add_image_bytes(jpeg_bytes(80, 50), prefix="frame")
    assert first.endswith(".jpg") and second.endswith(".jpg")
    assert first != second
    project.save_boxes(first, [Box(0, 5, 5, 40, 40), Box(1, 50, 10, 80, 50)])
    stats = project.stats()
    assert stats.total_images == 2
    assert stats.labeled_images == 1
    assert stats.total_boxes == 2
    assert stats.boxes_per_class[0] == 1


def test_invalid_image_bytes_are_rejected(project):
    with pytest.raises(ProjectError):
        project.add_image_bytes(b"definitely not an image")


def test_classes_crud_and_reindex(project):
    name = project.add_image_bytes(jpeg_bytes())
    project.save_boxes(name, [Box(0, 5, 5, 20, 20), Box(2, 30, 10, 60, 50)])
    project.add_class("cup")
    assert project.classes[-1] == "cup"
    project.rename_class(0, "thing")
    assert project.classes[0] == "thing"

    project.remove_class(1)  # remove "face"; box with id 2 becomes 1
    boxes = project.load_boxes(name)
    assert [b.label_id for b in boxes] == [0, 1]
    assert project.classes == ["thing", "cup"]


def test_prepare_dataset_exports_split_and_yaml(project):
    for index in range(4):
        name = project.add_image_bytes(jpeg_bytes(64 + index, 48), prefix="frame")
        project.save_boxes(name, [Box(index % 2, 4, 4, 30, 30)])
    project.add_image_bytes(jpeg_bytes(), prefix="unlabeled")  # must be excluded

    summary = project.prepare_dataset(val_ratio=0.5, seed=7)
    assert summary.labeled_images == 4
    assert summary.total_images == 4
    assert summary.val_images == 2
    assert summary.train_images == 2
    assert summary.yaml_path.exists()
    yaml_text = summary.yaml_path.read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    assert "0: 'object'" in yaml_text
    assert len(list((summary.root / "images" / "train").glob("*.jpg"))) == 2
    assert len(list((summary.root / "labels" / "val").glob("*.txt"))) == 2
    assert (summary.root / "classes.txt").exists()


def test_prepare_dataset_requires_labels(project):
    project.add_image_bytes(jpeg_bytes())
    with pytest.raises(ProjectError):
        project.prepare_dataset()


def test_single_image_dataset_is_reused_for_validation(project):
    name = project.add_image_bytes(jpeg_bytes())
    project.save_boxes(name, [Box(0, 2, 2, 40, 40)])
    summary = project.prepare_dataset(val_ratio=0.2)
    assert summary.train_images == 1
    assert summary.val_images == 1


def test_delete_image_removes_files_and_index(project):
    name = project.add_image_bytes(jpeg_bytes())
    project.save_boxes(name, [Box(0, 2, 2, 30, 30)])
    project.delete_image(name)
    assert project.images == []
    assert not project.image_path(name).exists()
    assert not project.label_path(name).exists()


def test_unsupported_suffix_import_is_ignored(project, tmp_path):
    junk = tmp_path / "note.txt"
    junk.write_text("x")
    assert project.import_images([junk]) == []
