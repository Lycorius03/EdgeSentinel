"""
Tests for tools.deploy_firmware — OpenMV H7 Plus 部署打包（官方 /flash 布局）。
布局：main.py 在根；模块在 lib/；模型在 models/；无 sd/ 子目录（SD 仅用于采集输出）。
"""
from tools.deployment.deploy_firmware import (
    FLASH_FILE,
    MODELS,
    MODULE_FILES,
    deploy,
)


class TestDeployLayout:
    # 验证 /flash 布局：main.py 根 + lib/ 模块 + models/ 模型

    def test_flash_layout(self, tmp_path):
        out = deploy(str(tmp_path))
        assert (tmp_path / FLASH_FILE).exists()
        assert (tmp_path / "lib" / "board_config.py").exists()
        assert (tmp_path / "lib" / "camera.py").exists()
        assert (tmp_path / "lib" / "mini_pipeline.py").exists()
        assert (tmp_path / "lib" / "data_collector.py").exists()
        # main.py 只在根，不在 lib/
        assert (tmp_path / "lib" / "main.py").exists() is False

    def test_all_modules_copied(self, tmp_path):
        out = deploy(str(tmp_path))
        assert out["modules"] == MODULE_FILES

    def test_no_model_bundle(self, tmp_path):
        # NN 已移除（2026-08-21）：部署包不再包含模型
        out = deploy(str(tmp_path))
        assert MODELS == []
        assert out["model"] is None
        assert not (tmp_path / "models").exists()

    def test_no_sd_subdir(self, tmp_path):
        # 无 sd/ 子目录（SD 仅用于数据输出，不参与部署包）
        deploy(str(tmp_path))
        assert not (tmp_path / "sd").exists()

    def test_manifest_written(self, tmp_path):
        deploy(str(tmp_path))
        manifest = (tmp_path / "lib" / "DEPLOY_MANIFEST.txt")
        assert manifest.exists()
        text = manifest.read_text(encoding="utf-8")
        assert "board_config.py" in text
        assert "/flash/lib" in text
        assert "/sdcard/experiments" in text
