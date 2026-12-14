# Kickoff prompt for Claude Code

Open this folder in Claude Code and paste the prompt below as your first message.

---

Read CLAUDE.md, docs/PLAN.md, and docs/honors_proposal.pdf to understand this project.

Then do the Setup section of docs/PLAN.md:

1. Check that the environment in environment.yml installs and that a local PySpark session
   starts on this Windows machine. If it fails, diagnose (Java, HADOOP_HOME, winutils) and
   tell me exactly what I need to install.
2. Look at the sibling folders soccer-event-baseline, Soccer, Soccer_span, and spark_lab
   (read only, do not change them). Tell me what is there that we can reuse: data loaders,
   feature extractors, Spark setup, and where the SoccerReplay-1988 data lives.
3. Write docs/DATA.md describing the dataset layout and the annotation fields you found.
4. Propose which distributed framework to use (Spark, Dask, or Ray) for video feature
   extraction on this machine, with reasons, and record it in docs/DECISIONS.md.

Stop after that and show me a summary before writing any pipeline code. Milestone 1 (week of
Nov 23) is due now and Milestone 2 is the week of Dec 7, so after setup we go straight to the
single-machine baseline extractor and the annotation analysis.
