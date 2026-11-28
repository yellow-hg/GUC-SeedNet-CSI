# GUC · SeedNet CSI · 工程入口（GNU make；Windows 亦可用 make.cmd）
#
#   make check    全量门禁（8 项）+ pytest，全绿 exit 0
#   make test     只跑契约测试
#   make clean    清理临时 pycache（不动数据与产物）
#   make help     显示用法

PY      ?= python
ROOT    ?= $(CURDIR)
export WATCHMAN_ROOT := $(ROOT)

.PHONY: check gate test clean help

help:
	@echo "make check    全量门禁（tools/run_all_checks.py + pytest）"
	@echo "make test     只跑 tests/ 契约测试"
	@echo "make clean    清理 __pycache__ / .pytest_cache"

gate:
	$(PY) tools/run_all_checks.py

check: gate
	@echo "[make check] ALL GREEN"

test:
	$(PY) -m pytest tests/ -q

clean:
	-$(PY) -c "import pathlib;[p.unlink() for p in pathlib.Path('.').rglob('*.pyc')]"
	-$(PY) -c "import pathlib,shutil;[shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"
	-$(PY) -c "import shutil;shutil.rmtree('.pytest_cache', ignore_errors=True)"
