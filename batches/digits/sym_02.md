TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- Use ONLY the Read tool to open the files listed under FILES. Do NOT run any code (no Bash, PowerShell or Python), do NOT search or list folders, and do NOT open any other file.
- Treat each file independently. Digits may repeat across files, so do not reason by elimination across files.

Each file describes one binary detector network trained on 8x8 grayscale images of handwritten digits (0-9). The network outputs one logit; logit > 0 means "this image is my target digit". Each network has exactly one target digit.

For each file, decide which digit (0-9) the network detects.

FILES:
1. D:\office\wsp-paper\items\digits\k8jztt.txt
2. D:\office\wsp-paper\items\digits\yw75d5.txt
3. D:\office\wsp-paper\items\digits\7ma8tm.txt
4. D:\office\wsp-paper\items\digits\vk9u82.txt
5. D:\office\wsp-paper\items\digits\xzk2em.txt
6. D:\office\wsp-paper\items\digits\f33r3m.txt
7. D:\office\wsp-paper\items\digits\zrna5c.txt
8. D:\office\wsp-paper\items\digits\7eshtz.txt

OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per file:
{"<ITEM id from the first line of the file>": {"digit": <integer 0-9>, "confidence": <number 0-1>, "evidence": "<at most 25 words>"}, ...}
Then reply with the single line: DONE <number of entries>
