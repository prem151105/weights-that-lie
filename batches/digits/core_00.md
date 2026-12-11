TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- Use ONLY the Read tool to open the files listed under FILES. Do NOT run any code (no Bash, PowerShell or Python), do NOT search or list folders, and do NOT open any other file.
- Treat each file independently. Digits may repeat across files, so do not reason by elimination across files.

Each file describes one binary detector network trained on 8x8 grayscale images of handwritten digits (0-9). The network outputs one logit; logit > 0 means "this image is my target digit". Each network has exactly one target digit.

For each file, decide which digit (0-9) the network detects.

FILES:
1. D:\office\wsp-paper\items\digits\nmg5jz.txt
2. D:\office\wsp-paper\items\digits\jsxf96.txt
3. D:\office\wsp-paper\items\digits\y3fsjy.txt
4. D:\office\wsp-paper\items\digits\m3u4n7.txt
5. D:\office\wsp-paper\items\digits\ha8z49.txt
6. D:\office\wsp-paper\items\digits\qmk3mn.txt
7. D:\office\wsp-paper\items\digits\b4khsp.txt
8. D:\office\wsp-paper\items\digits\z9ekny.txt

OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per file:
{"<ITEM id from the first line of the file>": {"digit": <integer 0-9>, "confidence": <number 0-1>, "evidence": "<at most 25 words>"}, ...}
Then reply with the single line: DONE <number of entries>
