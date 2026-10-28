# Git and GitHub workflow for a three-person team

## Branch rules

- `main`: integrated, tested, runnable code.
- Feature branch examples: `feat/chunk-loss-simulator`, `feat/unet-baseline`, `feat/fits-loader`, `fix/metric-range`.
- One issue/task per branch where practical; keep changes focused.
- Open a pull request, summarize the change, include test results, and ask another teammate to review.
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

If you are the only one working on a tiny prototype, direct commits to `main` are possible, but use feature branches once all three teammates are contributing. Do not run `git push --force` on shared branches unless the team has explicitly agreed to recover from a known problem.
