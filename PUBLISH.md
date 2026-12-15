# Publishing the study

1. Extract the repository ZIP. On GitHub create a repository named `coupled-duffing`. Upload the contents of the extracted folder, including the src, examples and tools directories, with README.md at the root. Keep the original large ZIP files outside this folder.
2. Put both unmodified original ZIPs together in a separate folder, for example D:\DuffingFiles. From the extracted repository folder run the following in Windows PowerShell with Python 3.12 installed.

```powershell
py -3.12 tools/prepare_release.py "D:\DuffingFiles"
```

On Linux use `python3 tools/prepare_release.py /path/to/originals`. Allow several GB of free space. A successful run creates public-release beside the originals. If it stops, retrieve intact original copies and retry. Never publish damaged copies or bypass a failed checksum.

3. Review inventory.txt and the retained content for confidential or third-party material. The builder excludes reviewer correspondence, response files, manuscript Markdown, logs and duplicate notebooks, then updates the public file manifest. Main data stays byte-identical. The results ZIP is repacked. Check the source, sample, notebook outputs, data and historical weights for permission to publish. Choose a license with the coauthors. No license has been assigned in this package.
4. Test the two new ZIPs with Duffing_Study.ipynb in a clean directory. Confirm cell 3 passes and run the replay including prediction checks. The original training process is optional.
5. Create a GitHub release tagged v1.0.0. Attach only the two ZIPs from public-release and SHA256SUMS.txt. The automatically generated source archives do not include these data. Publish after review, then check downloads while signed out.
6. After verifying public access, replace OWNER in the following manuscript sentence with your GitHub username and confirm the repository name.

The simulation data, implementation code and computational notebooks supporting this study are available at https://github.com/OWNER/coupled-duffing/releases/tag/v1.0.0. The repository README describes numerical validation, model training and prediction replay.
