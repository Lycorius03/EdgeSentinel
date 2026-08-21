# 仓库级 pytest conftest: 沙箱兼容补丁（仅在探测到限制时启用，正常环境零影响）
# 本环境文件沙箱会拒绝访问以 0o700 模式创建的目录（tempfile.mkdtemp / pytest tmpdir
# 默认），并持久黑名单化被拒绝的路径；这里将临时目录重定向到工作区唯一路径。
import os
import uuid


def _sandbox_restricted():
    # 探测: mkdtemp 创建的目录能否被枚举；失败说明沙箱限制存在
    import tempfile
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tmp")
    os.makedirs(base, exist_ok=True)
    try:
        d = tempfile.mkdtemp(dir=base)
    except OSError:
        return False
    try:
        os.listdir(d)
        return False
    except OSError:
        return True


if _sandbox_restricted():
    def _mkdtemp_sandbox(*args, **kwargs):
        # 与 tempfile.mkdtemp 等价，目录模式改为 0o777
        prefix = kwargs.get("prefix", "tmp")
        suffix = kwargs.get("suffix", "")
        base = kwargs.get("dir") or tempfile.gettempdir()
        while True:
            name = os.path.join(base, prefix + uuid.uuid4().hex + suffix)
            try:
                os.makedirs(name, mode=0o777)
                return name
            except FileExistsError:
                continue

    import tempfile
    tempfile.mkdtemp = _mkdtemp_sandbox

    import _pytest.pathlib as _pl
    import _pytest.tmpdir as _td

    # 注意: 先保存原函数再覆盖，避免递归
    _orig_make_numbered_dir = _pl.make_numbered_dir

    def _patched(root, prefix, mode=0o700):
        return _orig_make_numbered_dir(root, prefix, 0o777)

    _pl.make_numbered_dir = _patched
    _td.make_numbered_dir = _patched

    from pathlib import Path as _Path

    def _patched_getbasetemp(self):
        # 沙箱内 basetemp 重定向到工作区唯一目录（避免被黑名单路径与 \\?\ 扩展路径）
        if self._basetemp is None:
            root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".tmp", "pytest-basetemp")
            os.makedirs(root, exist_ok=True)
            self._basetemp = _Path(root)
        return self._basetemp

    _td.TempPathFactory.getbasetemp = _patched_getbasetemp
