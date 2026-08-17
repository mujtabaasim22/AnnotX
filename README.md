# Contributing to AnnotX

## About AnnotX

AnnotX is an AI-assisted, context-aware annotation and validation platform focused on reducing manual annotation effort through automation, AI-assisted workflows, and data validation.

The project is currently under active development, with internship contributions covering areas such as Python automation, context-aware annotation, WebUI development, testing, validation, and customer PoC support.

## GitHub Contribution Workflow

All contributions should follow the workflow below.

### 1. Fork the Repository

Fork the repository to your GitHub account.

### 2. Clone Your Fork

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### 3. Add the Original Repository

```bash
git remote add upstream https://github.com/<organization>/<repository-name>.git
```

### 4. Create a Feature Branch

Always work on a separate branch. Do not make changes directly on `main`.

```bash
git checkout main
git pull upstream main
git checkout -b feature/<short-description>
```

Example:

```bash
git checkout -b feature/add-object-detection
```

### 5. Implement Your Changes

Complete the assigned task while following the project's existing code structure and guidelines.

### 6. Run Tests

Run all available tests before creating a Pull Request.

```bash
<test-command>
```

### 7. Review Your Changes

```bash
git status
git diff
```

### 8. Commit Your Changes

Use a clear and meaningful commit message.

```bash
git add .
git commit -m "<meaningful commit message>"
```

### 9. Push Your Branch

```bash
git push origin feature/<short-description>
```

### 10. Create a Pull Request

Create a Pull Request on GitHub:

```text
YOUR_FORK/feature/<short-description>
        ↓
ORGANIZATION/main
```

The Pull Request should clearly describe:

* What was changed
* Why the change was made
* Tests performed
* Any known limitations
* Screenshots or demo results, where applicable

### 11. Address Review Comments

If changes are requested, update your branch and push again.

```bash
git add .
git commit -m "Address review comments"
git push origin feature/<short-description>
```

The existing Pull Request will automatically update.

### 12. Keep Your Branch Updated

If `main` has changed while you are working:

```bash
git checkout main
git pull upstream main
git checkout feature/<short-description>
git merge main
```

## Important

* **Do not commit directly to `main`.**
* **Always work through a feature branch and Pull Request.**
* **Run tests before submitting a Pull Request.**
* **Never commit passwords, API keys, tokens, or other secrets.**
* **Keep Pull Requests focused on a single task.**
* **Only maintainers should merge Pull Requests into `main`.**
* **Ask your mentor if you are unsure about the workflow.**
