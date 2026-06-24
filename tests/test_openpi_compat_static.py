from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class OpenPiCompatibilityStaticTest(unittest.TestCase):
    def test_no_removed_torch_six_import(self):
        text = (ROOT / "dataset" / "graspnet_dataset.py").read_text()
        self.assertNotIn("torch._six", text)

    def test_cpp_extensions_use_pytorch_2_tensor_accessors(self):
        paths = [
            *ROOT.glob("pointnet2/_ext_src/src/*.cpp"),
            ROOT / "knn" / "src" / "knn.h",
        ]
        for path in paths:
            with self.subTest(path=path.relative_to(ROOT)):
                text = path.read_text()
                self.assertNotRegex(text, re.compile(r"\.data<"))

    def test_cpp_extensions_avoid_removed_type_cuda_checks(self):
        paths = [
            ROOT / "pointnet2" / "_ext_src" / "include" / "utils.h",
            ROOT / "knn" / "src" / "knn.h",
        ]
        for path in paths:
            with self.subTest(path=path.relative_to(ROOT)):
                text = path.read_text()
                self.assertNotIn(".type().is_cuda()", text)

    def test_checkpoint_loads_are_explicit_for_torch_2_6_plus(self):
        paths = [ROOT / "demo.py", ROOT / "test.py", ROOT / "train.py"]
        for path in paths:
            with self.subTest(path=path.relative_to(ROOT)):
                text = path.read_text()
                for match in re.finditer(r"torch\.load\(([^)]*)\)", text):
                    call_args = match.group(1)
                    self.assertIn("weights_only=False", call_args)


if __name__ == "__main__":
    unittest.main()
