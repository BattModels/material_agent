# Working in this repo

- Driver runs on `venv_driver`, by path, with no module load and no venv
  activated: `./venv_driver/bin/python3 invoke.py`. `venv2` died in the
  EL8 -> EL9 migration — its interpreter was the Python/3.11.3-GCCcore-12.3.0
  module, which Rocky 9 does not carry. Not `venv_el9`: that has setuptools 84,
  and `autocat` imports `pkg_resources`, dropped in 81.
- `invoke.py ow` deletes its working directory, ONLY to be used on test workflows
- `.gitignore` is a single `*` — `git add -u` for tracked files, `-f` for new ones.
- `./publish_page.sh --push` rebuilds the public OER-GNoME page
  (https://matminator.github.io/OER-GNoME/) from the live fork's explog; omit
  `--push` to dry-run. Use the script, not `python -m oer_gnome_page`: it pins
  the interpreter, and bare `python` is the dead venv2.
