# Git and GitHub workflow

## Branch rules

- `main`: integrated, tested, runnable code.
- Feature branch examples: `feat/chunk-loss-simulator`, `feat/unet-baseline`, `feat/fits-loader`, `fix/metric-range`.
- One issue/task per branch where practical; keep changes focused.
- Open a pull request (or review your own diff before merging), summarize the change, and include test results.
- Never commit datasets, generated model weights, `.env`, API tokens, or personal credentials.

## Daily workflow

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/short-description
# edit and test
git status
git diff
git add path/to/changed_files
git commit -m "feat: explain what changed"
git push -u origin feat/short-description
```

Open a pull request on GitHub. After it is merged:

```bash
git switch main
git pull --ff-only origin main
git branch -d feat/short-description
```

For a tiny change, direct commits to `main` are possible, but feature branches keep the history easier to review. Before the first commit on any shared or laboratory computer, check which identity Git will use (`git config user.name` and `git config user.email`) and set the repository-local identity if it is wrong. Do not run `git push --force` unless you are deliberately correcting history and have checked the remote first.
