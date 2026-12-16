# Manual GitHub upload after running

Target: https://github.com/jameson475/DL-Project

The repository was not publicly readable during preparation (GitHub returned 404), so its current branch layout has not been verified. This package does not contact GitHub at runtime and performs no commits, pushes, uploads or remote edits.

1. Finish the Colab run and download `wp56_handoff.zip`.
2. Extract it. Review `github_upload/`; keep `drive_artifacts/` for the team Drive.
3. Sign in to the repository with your own account. Create a branch such as `wp5-wp6` from the team's current working/default branch.
4. Using a local clone, copy the **contents** of `github_upload/` into the repository root. Preserve the `src/`, `tests/`, `configs/` and `results/` paths. Do not create an extra enclosing `github_upload` directory inside the repository.
5. Check `git status` and the diff. Stage only the new WP5/6 files and generated small numerical reports/plots. Do not stage `data/`, `runs/`, `logs/`, model weights, source image archives, Drive credentials or tokens. Do not replace upstream `src/common/` files.
6. Run `python -m pytest -q tests` in the merged repository. Commit to your branch and push it yourself, then open a pull request for the group to review. If GitHub says you lack write access, ask the owner to add you or agree on a fork workflow.

For GitHub's web uploader, use **Add file > Upload files** on your new branch and retain the same directory paths. A local clone is usually easier for several nested files. Neither method requires uploading the entire training dataset or the handoff ZIP itself.

Do not overwrite an existing file if a teammate has independently created the same WP5/6 filename; compare the implementations first. The new filenames are listed in `WP56_FILES.json`.
