"""Run the EDA notebook on Databricks serverless compute.

https://dbc-f53e11ab-1356.cloud.databricks.com/editor/notebooks/2379098303531907?o=381846401626375
"""
import os
from pathlib import Path
import shutil
import webbrowser

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

NOTEBOOK_PATH = "/Users/kushal28shah@gmail.com/hostipital_project/hospital data eda"


def workspace():
    # VS Code ships a CLI that can reuse the signed-in Databricks profile.
    if not shutil.which("databricks") and not os.getenv("DATABRICKS_CLI_PATH"):
        extensions = Path.home() / ".vscode" / "extensions"
        cli = max(extensions.glob("databricks.databricks-*/bin/databricks.exe"),
                  key=lambda path: path.stat().st_mtime, default=None)
        if cli:
            os.environ["DATABRICKS_CLI_PATH"] = str(cli)
    return WorkspaceClient(profile=os.getenv("DATABRICKS_CONFIG_PROFILE", "kushal shah"))


def main():
    client = workspace()
    task = jobs.SubmitTask(
        task_key="eda",
        notebook_task=jobs.NotebookTask(notebook_path=NOTEBOOK_PATH),
    )
    pending = client.jobs.submit(run_name="Hospital readmission EDA", tasks=[task])
    print("Running EDA on Databricks:", client.jobs.get_run(pending.run_id).run_page_url,
          flush=True)
    run = pending.result()
    task_run = run.tasks[0]
    output = client.jobs.get_run_output(task_run.run_id)
    if output.notebook_output and output.notebook_output.result is not None:
        print(output.notebook_output.result)
    else:
        print("The notebook displays its results in Databricks.")
    url = task_run.run_page_url or run.run_page_url
    print("View results:", url)
    if url:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
