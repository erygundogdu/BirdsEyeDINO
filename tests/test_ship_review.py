import tempfile
import unittest
from pathlib import Path
from threading import Event

import numpy as np

from core.feature_bank import FeatureBank, KNNIndex
from core.project import Instance, Project, write_json
from core.ship_vlm import ensemble, proposals
from ship_review import CLASSES, Engine, margins, prepare_copy


class FakeClip:
    def encode(self, image, boxes):
        return np.eye(3, dtype=np.float32)[:len(boxes)]

    def language_scores(self, vectors):
        return vectors


class TestShipReview(unittest.TestCase):
    def test_margin_uses_all_classes_and_excludes_current_image(self):
        x = np.array([[.90, 0]]*5 + [[.86, 0], [.1, 0]], dtype=np.float32)
        bank = FeatureBank.build(x, np.array([1]*5 + [2, 0]), range(3))
        index = KNNIndex(bank, "cpu")
        query = np.array([[1., 0]], dtype=np.float32)
        index.replace("current", query, np.array([2]))
        self.assertEqual(index.vote(query, "current"), [(1, 1.)])
        self.assertEqual(index.vote(query, "other")[0][0], 2)
        result = index.vote(query, "current", margin_threshold=.05)[0]
        self.assertAlmostEqual(result[4], .04)
        self.assertTrue(result[-1])
        self.assertFalse(index.vote(query, "current", margin_threshold=.03)[0][-1])

    def test_holdout_labels_do_not_train_ensemble(self):
        x = np.vstack([np.eye(3), np.eye(3)])
        training = np.arange(6) < 3

        def predict(labels):
            return ensemble(x, x, x, np.array(labels), training, np.full(6, 200), np.zeros(6, bool))

        np.testing.assert_allclose(predict([0, 1, 2, 0, 1, 2]), predict([0, 1, 2, 2, 0, 1]))
        with self.assertRaises(ValueError):
            predict([0, 1, -1, 2, 2, 2])

    def test_full_draft_and_confirmed_labels_stay_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = Project(root/"base.yaml", dict(version=1, images=str(root/"images")))
            base.save(CLASSES)
            FeatureBank.build(np.eye(3, dtype=np.float32), np.arange(3), range(3)).save(base.bank_path)
            (root/"images").mkdir()
            (root/"labels").mkdir()
            (root/"training.txt").write_text("a.jpg")
            for key in ("a", "b"):
                (root/"images"/(key+".jpg")).touch()
                (root/"labels"/(key+".txt")).write_text("0 .1 .1 .1 .1\n1 .3 .3 .1 .1\n2 .7 .7 .1 .1\n")
            project = prepare_copy(base, root/"review", root/"labels", root/"training.txt")
            engine = Engine(project)
            keys, _ = engine.prepare(lambda *_: None, Event())
            image = np.zeros((100, 100, 3), np.uint8)
            vectors = np.eye(3, dtype=np.float32)
            stream = [(k, image, project.load_labels(k, 100, 100), vectors) for k in keys]
            self.assertEqual(len(margins(project, engine, stream)["a.jpg"]), 1)
            stream[0][2][1].class_id = 1
            snapshot = proposals(project, engine, stream, FakeClip())
            self.assertEqual(len(snapshot["b.jpg"]), 1)
            project.settings["margin_snapshot"] = "snapshot.json"
            write_json(project.root/"snapshot.json", snapshot)
            project.save(CLASSES)
            project.index_images()
            rows = project.load_labels("b.jpg", 100, 100)
            rows[0] = Instance(rows[0].box, 1)
            project.save_labels("b.jpg", rows, 100, 100)
            draft = project.root/"YOLO/labels/b.txt"
            self.assertEqual(len(draft.read_text().splitlines()), 3)
            self.assertEqual(len(project.label_path("b.jpg").read_text().splitlines()), 2)
            reopened = Project.load(project.config_path)
            restored = Engine(reopened)
            restored.prepare(lambda *_: None, Event())
            self.assertEqual(restored.knn.size, 0)
            self.assertNotIn("b.jpg", restored.training_keys)
            self.assertIsNone(reopened.load_labels("b.jpg", 100, 100)[1].class_id)
            self.assertEqual(len(reopened.proposals["b.jpg"]), 1)
