"""Prefect pipeline for the churn prediction project."""
import argparse
import subprocess
import time
import urllib.request
from pathlib import Path

from prefect import flow, task, get_run_logger

VENV_DIR = Path("venv")
PYTHON_BIN = VENV_DIR / "bin" / "python"
PY = str(PYTHON_BIN)
MAIN_PY = "main.py"
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def _run(cmd):
    """Run a command and make the task fail if it returns an error."""
    logger = get_run_logger()
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.stdout:
        logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stdout)
        logger.error(result.stderr)
        raise RuntimeError("Command failed: " + " ".join(cmd))


# ---------------------------------------------------------------------------
# TASKS - project / environment
# ---------------------------------------------------------------------------
@task(name="fetch-project")
def fetch_project():
    """Get the latest version of the project from the remote git repo."""
    _run(["git", "pull", "origin", "main"])


@task(name="create-venv")
def create_venv():
    """Create the virtual environment if it does not exist."""
    if not VENV_DIR.exists():
        _run(["python3", "-m", "venv", "venv"])


@task(name="install-dependencies")
def install_dependencies():
    """Install the packages listed in requirements.txt."""
    _run([PY, "-m", "pip", "install", "-r", "requirements.txt"])


# ---------------------------------------------------------------------------
# TASKS - code quality (flake8, bandit, pytest)
# ---------------------------------------------------------------------------
@task(name="format-code")
def format_code():
    """Style/format check with flake8 (pycodestyle rules)."""
    _run([PY, "-m", "flake8", "--select=E,W", "--max-line-length=100", *CODE_FILES])


@task(name="code-quality")
def check_quality():
    """Quality check with flake8 (errors, unused imports, complexity)."""
    _run([PY, "-m", "flake8", "--select=F,C90", "--max-complexity=10", *CODE_FILES])


@task(name="code-security")
def check_security():
    """Security scan with bandit (medium severity and above)."""
    _run([PY, "-m", "bandit", "-ll", "-q", *CODE_FILES])


@task(name="unit-tests")
def run_tests():
    """Run the unit tests with pytest."""
    _run([PY, "-m", "pytest", "test_model_pipeline.py", "-q"])


# ---------------------------------------------------------------------------
# TASKS - data / model
# ---------------------------------------------------------------------------
@task(name="prepare-data")
def prepare_data():
    """Data preparation."""
    _run([PY, MAIN_PY, "--prepare"])


@task(name="train-model")
def train_model():
    """Model training."""
    _run([PY, MAIN_PY, "--train"])


@task(name="save-model")
def save_model():
    """Save the trained model."""
    _run([PY, MAIN_PY, "--save"])


@task(name="load-model")
def load_model():
    """Load the saved model."""
    _run([PY, MAIN_PY, "--load"])


@task(name="evaluate-model")
def evaluate_model():
    """Evaluate the model."""
    _run([PY, MAIN_PY, "--evaluate"])


@task(name="predict")
def predict():
    """Run predictions (main.py --test prints 5 predictions)."""
    _run([PY, MAIN_PY, "--test"])


@task(name="run-api")
def run_api():
    """(Re)start the FastAPI server in the background so the flow can finish."""
    logger = get_run_logger()

    # Stop any previous instance, so the new one loads the latest model
    subprocess.run(["pkill", "-f", "uvicorn app:app"], check=False)
    time.sleep(1)

    log_file = open("uvicorn.log", "a")
    subprocess.Popen(
        [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # keeps running after the flow ends
    )

    # Wait until the API answers (max 20 seconds)
    for _ in range(20):
        try:
            urllib.request.urlopen(
                "http://127.0.0.1:8000/",
                timeout=1
            )  # nosec B310
            logger.info("API is up: http://127.0.0.1:8000/docs")
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError("API did not start. Check uvicorn.log")


# ---------------------------------------------------------------------------
# FLOWS
# ---------------------------------------------------------------------------
@flow(name="install", log_prints=True)
def flow_install():
    """Create the venv and install dependencies."""
    create_venv()
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    """Format check, quality, security, unit tests."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def flow_train():
    """Prepare data, train and save the model."""
    prepare_data()
    train_model()
    save_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    """Load the saved model and evaluate it."""
    load_model()
    evaluate_model()


@flow(name="predict", log_prints=True)
def flow_predict():
    """Run predictions."""
    predict()


@flow(name="api")
def flow_api():
    run_api()


@flow(name="all", log_prints=True)
def flow_all():
    """Full pipeline: fetch, install, code checks, then data/model steps."""
    fetch_project()
    install_dependencies()
    flow_code()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()
    run_api()


# ---------------------------------------------------------------------------
# TASKS - Docker (CD)
# ---------------------------------------------------------------------------
IMAGE = "wajd_benhajyahia_4das8_mlops"
REMOTE_IMAGE = f"wbhy123/{IMAGE}:latest"
CONTAINER = "api"


@task(name="docker-build")
def docker_build():
    """Build the Docker image."""
    if not Path("classifier.joblib").exists():
        raise RuntimeError("classifier.joblib is missing: train the model first")
    _run(["docker", "build", "-t", IMAGE, "."])


@task(name="docker-run")
def docker_run():
    """Replace the old container and check that the model is loaded."""
    subprocess.run(["docker", "rm", "-f", CONTAINER, "churn-api"], check=False)
    _run(["docker", "run", "-d", "-p", "8000:8000", "--name", CONTAINER,
          "--log-driver", "syslog",
          "--log-opt", "syslog-address=udp://172.28.0.10:9000",
          "--log-opt", "syslog-format=rfc3164",
          "--log-opt", "tag={{.Name}}",
          IMAGE])
    for _ in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/", timeout=2) as r:  # nosec B310
                if b'"model_loaded":true' in r.read():
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("API not ready. Check: docker logs api")


@task(name="docker-push")
def docker_push():
    """Tag the image and push it to Docker Hub."""
    _run(["docker", "tag", IMAGE, REMOTE_IMAGE])
    _run(["docker", "push", REMOTE_IMAGE])


@flow(name="cd", log_prints=True)
def flow_cd():
    """Build, test the container, then publish the image."""
    docker_build()
    docker_run()
    docker_push()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "all": flow_all,
    "api": flow_api,
    "cd": flow_cd,
}


def main():
    """Command-line entry point: python pipeline_prefect.py --flow <name>."""
    parser = argparse.ArgumentParser(description="Prefect ML pipeline")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
