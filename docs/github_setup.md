# GitHub setup: first push and daily workflow

## 1. Configure Git once on each computer

```bash
git --version
git config --global user.name "Your Name"
git config --global user.email "your-github-email@example.com"
```

Use an email address associated with your GitHub account. Git identity labels commits; it is not GitHub authentication. On a shared or laboratory computer, set the identity for this repository only (`git config --local user.name ...` and `git config --local user.email ...`) and check it with `git config user.name` and `git config user.email` before the first commit, because a global identity left by another user will be recorded on your commits.

## 2. Set up SSH authentication (recommended for repeated pushes)

First check whether you already have a key so you do not overwrite one:

```bash
ls -la ~/.ssh
```

If you do not have an appropriate SSH key, create one:

```bash
ssh-keygen -t ed25519 -C "your-github-email@example.com"
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

Copy the **public** key output only. On GitHub, open **Settings → SSH and GPG keys → New SSH key**, paste it and save. Never share or upload `~/.ssh/id_ed25519` (the private key). Test:

```bash
ssh -T git@github.com
```

Follow GitHub's official SSH documentation if setup differs: https://docs.github.com/en/authentication/connecting-to-github-with-ssh

## 3. Create the empty GitHub repository

On GitHub, create a repository named `AstroRecoverAI`. A private repository is a sensible default while the project is in development; make it public later only when your course rules and dataset licenses allow it. **Do not initialize it with a README, license or .gitignore**, because this local scaffold already contains those files.

## 4. Make the first push from the project root

Run these commands from inside the extracted `AstroRecoverAI` folder:

```bash
git init -b main
git status
git add .
git status
git diff --cached --stat
git commit -m "chore: initialize AstroRecover AI scaffold"
git remote add origin git@github.com:YOUR_USERNAME/AstroRecoverAI.git
git remote -v
git push -u origin main
```

Replace `YOUR_USERNAME` with the GitHub account or organization that owns the repository. If `git remote add origin` says origin already exists, inspect it with `git remote -v` before changing anything. Confirm the repository page shows your files after the push.

## 5. Clone on another computer

To work on the project from a second computer, clone it there (for a private repository, that computer needs your SSH key or other access). If you later decide to add collaborators, open **Settings → Collaborators** (the exact menu label may vary). The clone commands are:

```bash
git clone git@github.com:YOUR_USERNAME/AstroRecoverAI.git
cd AstroRecoverAI
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,ml,ui,astro]'
pytest
```

## 6. Normal daily workflow for each task

Update `main`, then create a branch:

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/chunk-loss-simulator
```

After making a focused change:

```bash
git status
git diff
git add src/astrorecover/transmission tests
git commit -m "feat: add deterministic chunk loss simulation"
git push -u origin feat/chunk-loss-simulator
```

Open a Pull Request on GitHub, review the diff yourself, and verify the tests pass. Merge into `main` only when the change is understood and runnable.

After the PR is merged:

```bash
git switch main
git pull --ff-only origin main
git branch -d feat/chunk-loss-simulator
```

## 7. What belongs in Git and what does not

**Commit:** Python source, tests, YAML configs, documentation, small example assets only when licensing permits, and the metadata needed to reproduce experiments.

**Do not commit:** datasets, FITS archives, model checkpoints, generated result folders, credentials, `.env`, API keys, or private data. This repository includes `.gitignore` rules for the common cases. Before a commit, run `git status` and inspect `git diff --cached`.

If a secret was committed, deleting it in a later commit is not enough because it remains in Git history. Revoke/rotate the secret immediately, then follow GitHub's sensitive-data removal guidance.

## 8. Commit message style

- `feat: add chunk-loss simulator`
- `fix: handle edge tiles correctly`
- `test: cover deterministic loss masks`
- `docs: describe RealBlur split policy`
- `refactor: separate image IO from pipeline`

Push a coherent commit at the end of each meaningful task or work session. Do not commit every keystroke, and do not leave a week of uncommitted work on one laptop.
