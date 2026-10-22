# Publish this folder to a private GitHub repository (Windows)

1. Extract `dyslexia-handwriting-research-github-ready.zip` into `Downloads`. It should produce the folder `dyslexia-handwriting-research`.
2. Log into GitHub and select **New repository**. Call it `dyslexia-handwriting-research`. Choose **Private**. Leave **Add README**, **Add .gitignore** and **Choose a license** unchecked (these files are already present or rights are not yet confirmed).
3. Open PowerShell and run the commands below. Replace YOUR_GITHUB_USERNAME with your own GitHub username. Ensure Git for Windows is installed.

```powershell
cd "$env:USERPROFILE\Downloads\dyslexia-handwriting-research"
git init
git add .
git commit -m "Add handwriting model experiment and verified results"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/dyslexia-handwriting-research.git
git push -u origin main
```

If Git prompts you to sign in, use GitHub's normal browser sign-in or an approved credential manager. GitHub does not accept your account password at the command line.

4. Open the private repository and check that `README.md`, `src/`, both figures folders and both results CSVs are visible. Open a PNG and an SVG to confirm both render.
5. Once Dr. Taufique agrees, invite him using **Settings > Collaborators and teams > Add people**. Keep it private unless the project permits public release.

Note: This is a lightweight research code-and-results repository. It intentionally does not include the raw image dataset or all 50 trained weights. Keep the saved model checkpoint bundles separately and supply them privately if requested.
