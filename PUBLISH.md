# Upload the repository to GitHub

Create an empty GitHub repository named `aerospace-testbench-analytics` in your account. Leave GitHub’s README, license and gitignore options unselected when creating it. Copy its HTTPS URL from Quick Setup. [GitHub’s guide to uploading local code](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

In a terminal at the local repository root, initialize Git and check which files will be added.

```text
git init -b main
git add .
git status --short
```

The staged files should include source code, instructions, label-free samples, compact model artifacts and measured reports. The generated datasets, virtual environments, predictions, caches and `.env` files are ignored. Review the list before committing. Replace `YOUR-USERNAME` with your own account name or paste the URL you copied.

```text
git commit -m "Add synthetic testbench analytics portfolio"
git remote add origin https://github.com/YOUR-USERNAME/aerospace-testbench-analytics.git
git remote -v
git push -u origin main
```

Sign in when your Git credential manager prompts you. After pushing, open the GitHub repository and check that the README displays both plots and that the project links open.

