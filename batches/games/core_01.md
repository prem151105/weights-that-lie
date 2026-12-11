TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- Use ONLY the Read tool to open the files listed under FILES. Do NOT run any code (no Bash, PowerShell or Python), do NOT search or list folders, and do NOT open any other file.
- Treat each file independently. Games may repeat across files and some games may not appear, so do not reason by elimination across files.

Each file describes one policy network trained (by imitating an expert) to play exactly ONE of these four grid games:
- catch: Catch: the agent sits on the bottom row and moves left/right; one object falls from the top one row per step; the agent scores by being under the object when it reaches the bottom row.
- dodge: Dodge: the agent sits on the bottom row and moves left/right; hazards fall from the top one row per step; the agent must not be under a hazard when it reaches the bottom row.
- cross: Crossing: the agent starts on the bottom row and moves up/down; hazards (cars) slide horizontally along the middle rows and wrap around; the agent scores by reaching the top row without being hit.
- forage: Forage: the agent moves in four directions anywhere on the grid; one object (food) sits still somewhere and one hazard (a ghost) chases the agent; the agent scores by reaching the food without being caught.

Observation: 3 channels x 8x8 grid (channel 0 = agent, 1 = objects, 2 = hazards; a cell is 1 if occupied, else 0). The policy takes the action with the highest of its 5 output logits [noop, left, right, up, down].

For each file, decide which game the network was trained on.

FILES:
1. D:\office\wsp-paper\items\games\yb9r8c.txt
2. D:\office\wsp-paper\items\games\gm9yn8.txt
3. D:\office\wsp-paper\items\games\mzkwcp.txt
4. D:\office\wsp-paper\items\games\8jhshr.txt

OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per file:
{"<ITEM id from the first line of the file>": {"game": "<catch|dodge|cross|forage>", "confidence": <number 0-1>, "evidence": "<at most 25 words>"}, ...}
Then reply with the single line: DONE <number of entries>
