"""
Git repository scraper for fetching code from git repositories.
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional

from .code_scraper import CodeScraper
from .models import ScrapedCodebase

logger = logging.getLogger(__name__)


class GitScraper:
    """Scrape code from Git repositories."""

    def __init__(
        self,
        file_extensions: Optional[list[str]] = None,
        exclude_dirs: Optional[list[str]] = None,
        max_file_size_kb: int = 500,
    ):
        """
        Initialize Git scraper.

        Args:
            file_extensions: List of file extensions to include
            exclude_dirs: List of directories to exclude
            max_file_size_kb: Maximum file size in KB
        """
        self.file_extensions = file_extensions
        self.exclude_dirs = exclude_dirs
        self.max_file_size_kb = max_file_size_kb

    def scrape_remote(
        self,
        repo_url: str,
        branch: Optional[str] = None,
        depth: int = 1,
    ) -> ScrapedCodebase:
        """
        Clone and scrape a remote Git repository.

        Args:
            repo_url: URL of the Git repository
            branch: Specific branch to clone (default: default branch)
            depth: Clone depth (1 for shallow clone)

        Returns:
            ScrapedCodebase with all files
        """
        try:
            from git import Repo
        except ImportError:
            raise ImportError("gitpython is required. Install with: pip install gitpython")

        logger.info(f"Cloning repository: {repo_url}")

        # Clone to temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            clone_args = {
                "url": repo_url,
                "to_path": temp_dir,
                "depth": depth,
            }
            if branch:
                clone_args["branch"] = branch

            try:
                Repo.clone_from(**clone_args)
            except Exception as e:
                logger.error(f"Failed to clone repository: {e}")
                raise

            # Scrape the cloned repository
            code_scraper = CodeScraper(
                file_extensions=self.file_extensions,
                exclude_dirs=self.exclude_dirs,
                max_file_size_kb=self.max_file_size_kb,
            )

            codebase = code_scraper.scrape(temp_dir)
            codebase.root_path = repo_url
            codebase.name = self._extract_repo_name(repo_url)

            return codebase

    def scrape_local(
        self,
        repo_path: str | Path,
        include_history: bool = False,
    ) -> ScrapedCodebase:
        """
        Scrape a local Git repository.

        Args:
            repo_path: Path to the local repository
            include_history: Include historical file versions

        Returns:
            ScrapedCodebase with all files
        """
        repo_path = Path(repo_path).resolve()

        if not (repo_path / ".git").exists():
            logger.warning(f"Path is not a Git repository: {repo_path}")

        code_scraper = CodeScraper(
            file_extensions=self.file_extensions,
            exclude_dirs=self.exclude_dirs,
            max_file_size_kb=self.max_file_size_kb,
        )

        codebase = code_scraper.scrape(repo_path)

        if include_history:
            self._add_history_metadata(codebase, repo_path)

        return codebase

    def _extract_repo_name(self, repo_url: str) -> str:
        """Extract repository name from URL."""
        # Handle various URL formats
        name = repo_url.rstrip("/")
        if name.endswith(".git"):
            name = name[:-4]
        name = name.split("/")[-1]
        return name

    def _add_history_metadata(self, codebase: ScrapedCodebase, repo_path: Path):
        """Add Git history metadata to files."""
        try:
            from git import Repo

            repo = Repo(repo_path)

            for code_file in codebase.files:
                try:
                    # Get commit history for file
                    rel_path = str(Path(code_file.path).relative_to(repo_path))
                    commits = list(repo.iter_commits(paths=rel_path, max_count=10))

                    if commits:
                        # Store metadata (could extend CodeFile model)
                        logger.debug(
                            f"File {rel_path} has {len(commits)} recent commits"
                        )
                except Exception as e:
                    logger.debug(f"Could not get history for {code_file.path}: {e}")

        except ImportError:
            logger.warning("gitpython not installed, skipping history")
        except Exception as e:
            logger.warning(f"Could not read Git history: {e}")


def scrape_git_repo(
    repo_url_or_path: str,
    branch: Optional[str] = None,
    extensions: Optional[list[str]] = None,
) -> ScrapedCodebase:
    """
    Convenience function to scrape a Git repository.

    Args:
        repo_url_or_path: URL or local path to repository
        branch: Branch to clone (for remote repos)
        extensions: File extensions to include

    Returns:
        ScrapedCodebase with all files
    """
    scraper = GitScraper(file_extensions=extensions)

    if repo_url_or_path.startswith(("http://", "https://", "git@")):
        return scraper.scrape_remote(repo_url_or_path, branch=branch)
    else:
        return scraper.scrape_local(repo_url_or_path)
