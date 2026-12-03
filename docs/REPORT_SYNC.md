# Updating the RL report

Edit the LaTeX source and figures in [report/](../report/) and merge the changes into `main`. The **Sync RL report to Overleaf** workflow sends this directory to the [existing Overleaf project](https://www.overleaf.com/project/6b026e80ab1670395864465d). Open Overleaf and click **Recompile** to see the updated PDF. The main document is `main.tex`.

Edit shared report files through GitHub and use Overleaf to review and compile. If someone edits a managed file in Overleaf, the next sync checks it against the last published version. For a conflict, merge that edit into the matching GitHub file and rerun the workflow.

For initial setup, add an Overleaf Git authentication token as an Actions repository secret named `OVERLEAF_GIT_TOKEN`, then run **Sync RL report to Overleaf** on `main`. The first run verifies the live files against the starting GitHub copy. Store the token only in the repository secret.
