# Cluster job scripts

Slurm scripts for the runs that needed a GPU (simulator calibration, the reconstruction network,
the language-model fine-tunes). They were written for one university cluster and are kept as a
record of what was run.

`YOUR_ACCOUNT` stands for the Slurm account, which is also part of the scratch path. To run the
scripts, put your own account in:

```bash
grep -rl YOUR_ACCOUNT hpc scripts docs | xargs sed -i '' 's/YOUR_ACCOUNT/<your account>/g'
```

No sponsor data was copied to the cluster. Those jobs used simulated images only.
