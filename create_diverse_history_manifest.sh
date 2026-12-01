#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/prompts
cat > data/prompts/history_train_diverse_200_v1.txt <<'PROMPTS'
A web server handles many connections but throughput falls as you add threads. Walk through three possible bottlenecks and how you would distinguish them.
Explain why a CPU cache line can become a performance bottleneck even when two threads write to different variables.
I have a program that occasionally deadlocks after hours of operation. What evidence would you collect before changing its locks?
Contrast memory-mapped files with ordinary read and write system calls for a large sequential scan.
Design a fair scheduling policy for background jobs that must not delay interactive requests.
What could cause page faults to spike when a database's working set barely changes?
Give a concrete example of a race condition that cannot be fixed simply by making one integer atomic.
Review this claim: increasing thread count always improves CPU utilization and latency. Where does it fail?
Describe what happens between a process calling fork and its child writing to a copy-on-write page.
An application stalls every few minutes but shows low average CPU usage. Propose a measurement plan.
How would you diagnose unexpectedly high tail latency in a multithreaded memory allocator?
Explain the tradeoff between busy-waiting and blocking when many workers share a queue.
Suppose a server has two NUMA nodes. How can memory placement affect request latency?
Compare a mutex, semaphore, and condition variable using the same producer-consumer problem.
What changes when a program switches from buffered I/O to direct I/O?
Explain why instruction reordering matters in lock-free algorithms, using a simple two-thread example.
A service works after startup but degrades over a day. How could you distinguish a leak from fragmentation?
Write pseudocode for a work-stealing scheduler and discuss when it performs poorly.
A process is I/O-bound on paper but still spends time in kernel mode. What might be happening?
Explain the relationship between context switches, CPU caches, and p99 response time.

Write a Python function that detects a cycle in a directed graph, and explain its complexity.
My recursive tree traversal crashes on a deeply nested input. Suggest an iterative replacement and explain the tradeoff.
Find the bug in this pseudocode: for i from 0 to n, access array[i], where the array has n entries. Discuss boundary testing.
Compare merge sort and quicksort when the input is almost sorted and memory is limited.
Show how you would design unit tests for a function that parses dates across time zones.
A hash map implementation is slow only when keys share a prefix. What hypotheses would you investigate?
Explain how to implement an LRU cache with constant-time get and put operations.
Given a stream of integers, describe an algorithm to maintain the median without sorting the entire stream.
Refactor a long function that mixes database access, validation, and HTTP responses into testable pieces.
Write SQL to find customers with two purchases on different days, then discuss indexes for the query.
When would a trie be a better fit than a hash table? Give an example that isn't autocomplete.
A binary search implementation sometimes loops forever. Show the invariant needed to ensure termination.
Design a retry mechanism with exponential backoff that avoids synchronized retry storms.
Compare depth-first and breadth-first search on a graph with millions of nodes but little available RAM.
Explain a dynamic programming solution to minimum coin change and a case where a greedy approach fails.
Write a small parser for comma-separated numbers, including a strategy for malformed input.
Why can floating-point equality checks fail? Give two concrete programming scenarios.
Describe how you'd test that a concurrent queue never loses or duplicates items under stress.
A REST endpoint returns duplicate records after pagination. Where could the consistency problem originate?
Sketch an algorithm for detecting duplicate files without reading every file fully on the first pass.

Trace a browser request from typing a URL to seeing the first rendered text, noting DNS, transport, and application steps.
A video call has low packet loss but frequent freezes. What network measurements would you inspect?
Explain why a TCP connection may be slow over a high-bandwidth, high-latency link.
Compare QUIC and TCP when a mobile device changes networks mid-session.
Our service passes health checks but some users see timeouts. How would you narrow down the fault domain?
What information does an HTTPS certificate prove, and what does it not prove?
A firewall rule appears correct but outgoing requests still fail. Propose a structured debugging sequence.
Explain how a content delivery network handles a cache miss for a static image.
Why is it dangerous to trust an IP address from an HTTP forwarding header without understanding the proxy chain?
Design a rate limiter that remains reasonably fair when requests are distributed across several servers.
A DNS record was updated but some clients still see the old address. Explain why.
Compare symmetric encryption with public-key cryptography using a realistic messaging scenario.
How does a load balancer avoid sending new requests to an unhealthy instance while preserving existing sessions?
An API client gets intermittent 429 responses. Describe a respectful backoff and recovery strategy.
Explain what happens when a packet is larger than the path MTU, and why black-hole behavior can occur.
Assess a proposal to store user passwords using plain SHA-256 without salts. What would you change?
Describe a safe procedure for rotating an application signing key without suddenly breaking existing sessions.
Why can a VPN improve privacy on a public Wi-Fi network without making all browsing anonymous?
Compare the failure modes of DNS-based failover and an application-layer reverse proxy.
An encrypted service shows unexpectedly high connection setup latency. What would you profile first?

Explain how gradient clipping changes neural network training and when it can mask a deeper problem.
A classifier reports 99% accuracy on a rare-event dataset. How would you evaluate whether it is useful?
Compare batch normalization and layer normalization in a transformer-style model.
A recommendation system's offline metric improves but user engagement falls. List plausible explanations.
Describe why a language model can produce fluent yet unsupported claims, using an example.
What does temperature change during token sampling, and what does it leave unchanged?
Explain the difference between data leakage and ordinary overfitting in a predictive model.
A regression model performs poorly after deployment despite strong validation results. How would you investigate distribution shift?
Sketch an experiment to measure whether an embedding model preserves semantic similarity across paraphrases.
Describe the pros and cons of using approximate nearest-neighbor search for millions of vectors.
Why might a bigger batch size produce higher throughput but worse latency for an online model?
Compare supervised fine-tuning and reinforcement learning when optimizing an assistant's behavior.
Explain why sparse mixtures of experts can reduce active compute without reducing total parameter storage.
A routing model keeps selecting a small set of experts. What measurements would reveal load imbalance?
Design an ablation study that separates the value of a predictor from the value of a cache policy.
Contrast precision and recall when the cost of a false negative is much higher than a false positive.
How does a retrieval-augmented assistant differ from a model that only relies on parameters?
Discuss two reasons why adding training examples might stop improving nearest-neighbor prediction accuracy.
A benchmark improves by 0.3%. How would you decide whether that improvement is meaningful?
Propose a method to measure inference latency without accidentally mixing prompt processing with decoding.

Why does a spinning bicycle wheel resist changes to its orientation? Build an intuitive explanation.
A bridge vibrates more when pedestrians walk in step. Explain resonance and how an engineer could mitigate it.
Compare heat transfer through conduction, convection, and radiation using an ordinary kitchen.
Explain how a refrigeration cycle moves heat from a cold interior to a warm room.
A solar panel produces less electricity on a very hot sunny day than expected. What physical effects matter?
Derive the relationship between force, mass, and acceleration for a cart pulled along a frictionless track, then discuss real-world deviations.
Why can an aircraft fly at high altitude where the air is less dense?
Explain the difference between voltage and electrical potential energy without relying on a water-pipe analogy.
Design a simple experiment to estimate the efficiency of a small electric motor.
How does a microphone turn changes in air pressure into an electrical signal?
A metal lid loosens after warm water is poured over it. Explain what expands and why.
Compare a flywheel and a battery as ways to store energy for short bursts.
Explain why two pendulums with different masses can have nearly the same period.
What physical tradeoffs determine the shape of a wind-turbine blade?
A car's brakes overheat on a long descent. Where does the energy go, and how could overheating be reduced?
Describe how a thermocouple measures temperature using two different metals.
Why does a straw appear bent in a glass of water? Trace the light path qualitatively.
Explain why GPS satellites require relativistic time corrections for precise positioning.
A sensor reads noisy values near a large motor. Suggest possible electrical and mechanical causes.
Compare a hydraulic press and a screw jack as devices for multiplying applied force.

Explain how a kidney balances water conservation with removal of dissolved waste.
Why do some bacterial infections become resistant to treatments that previously worked?
Contrast innate and adaptive immune responses using the timeline of a respiratory infection.
A plant's leaves wilt even though the soil is moist. What biological explanations are possible?
Describe how neurons communicate at a chemical synapse and why the signal usually travels one way.
How do mitochondria convert chemical energy into a form cells can use?
Explain how sleep can affect memory consolidation, distinguishing hypotheses from established findings.
Describe what happens to oxygen and carbon dioxide as blood passes through the lungs.
Why does exercise change breathing rate even before blood oxygen levels fall substantially?
Compare natural selection and genetic drift using two small isolated populations.
What role do enzymes play in digestion, and why does temperature matter?
How does the body regulate blood glucose after a carbohydrate-rich meal?
Explain the ecological relationship between fungi and tree roots in a forest.
A patient has a laboratory measurement outside a reference range. Explain why a single number rarely gives a complete diagnosis.
How does the nervous system coordinate a fast withdrawal reflex before conscious awareness?
Contrast DNA replication with transcription at the level of inputs and outputs.
Why is biodiversity important when an ecosystem experiences a sudden disturbance?
Describe the steps of wound healing and factors that can delay the process.
Explain how a vaccine can create immune memory without causing the target disease.
How can dehydration affect circulation and temperature regulation during strenuous activity?

Explain how a river gradually builds a delta and why dams can change that process.
A city is warmer than neighboring rural areas after sunset. What causes the urban heat-island effect?
Compare weather forecasting and climate projection in terms of timescale, assumptions, and uncertainty.
Why can a hurricane strengthen over warm ocean water and weaken after landfall?
How do glaciers reshape mountain valleys over thousands of years?
Describe how scientists infer past temperatures from ice cores, including limitations of the method.
Why do coastal communities experience different tidal ranges even when influenced by the same Moon?
Explain the difference between groundwater recharge and surface runoff after heavy rain.
A lake suddenly develops a large algae bloom. What conditions might have changed?
How can volcanic eruptions affect air traffic far from the eruption site?
Compare the carbon cycle in a forest with the carbon cycle in the open ocean.
Why are some deserts found near coastlines even though they border large bodies of water?
Describe how plate tectonics explains both mountain building and deep ocean trenches.
A satellite image shows a rapidly shrinking snowpack. What additional data would you need before attributing a cause?
Explain how coral bleaching happens and why it does not always immediately mean the coral is dead.
What conditions can produce a strong temperature inversion in a valley?
How do wetlands reduce flood risk, and where can that protection be limited?
Compare the ecological effects of an invasive species with those of a native species becoming unusually abundant.
Why do different regions experience monsoon-like seasonal rain patterns?
Explain how scientists measure changes in sea level while accounting for movement of the land itself.

A box has three red and two blue balls. Two are drawn without replacement. Calculate the chance they have different colors and show the reasoning.
Explain the difference between correlation and causation using a counterexample from everyday life.
Prove that the sum of two even integers is even, then explain why the argument generalizes.
Two trains start 180 kilometers apart and move toward each other at 70 and 50 kilometers per hour. When do they meet?
What does an eigenvector represent geometrically? Give a simple two-dimensional example.
A medical test has high sensitivity but low disease prevalence. Explain why a positive result may still be uncertain.
Compare the arithmetic and geometric means, including a case where they answer different questions.
An algorithm doubles its input size and takes four times as long. What complexity class might fit, and what else could explain the observation?
Walk through a simple proof by contradiction and identify the assumption being rejected.
How would you determine whether two events are independent from a joint probability table?
A biased coin lands heads with probability 0.6. Find the probability of exactly three heads in five tosses.
Explain how changing the sample size affects the width of a confidence interval, holding other factors fixed.
Find the derivative of x squared times the sine of x, and explain the rule you applied.
Give an intuitive account of Fourier decomposition using a sound signal with several pitches.
A graph has weighted edges and no negative weights. Explain when Dijkstra's algorithm is appropriate.
Why can a local maximum differ from the global maximum? Construct a simple example.
Explain what a Markov chain is by modeling weather over three possible states.
A shop reduces a price by 20% and then increases it by 20%. Is the final price unchanged? Show the calculation.
Describe the difference between a necessary and a sufficient condition using a mathematical statement.
A survey uses a convenience sample from one neighborhood. Explain why its large sample size alone does not remove bias.

Compare inflation and a one-time increase in the price of a particular product.
Why might a central bank raise interest rates even if that slows short-term economic activity?
Explain the tradeoffs between buying and leasing equipment for a small manufacturing business.
A store sells more units after lowering prices but earns less revenue. Show how this could happen.
What distinguishes an insurance pool from a savings account for handling uncertain future costs?
Discuss why railroads changed the economics of transporting perishable food.
How did the printing press affect the speed and distribution of knowledge in early modern Europe?
Explain how a government bond's market price can move when interest rates change.
Compare progressive and flat income-tax structures using a hypothetical household budget.
How did improvements in sanitation change urban life during industrialization?
Describe why trade networks can spread technologies as well as goods.
What does opportunity cost mean for a student choosing between work and an extra course?
Explain how standard weights and measures make transactions between strangers easier.
A local business faces a sudden shortage of a key input. What are possible short-run responses?
Compare a public library's role today with its role before widespread internet access.
Why can a country's GDP rise even if many residents feel financially worse off?
Describe the historical challenges of navigating oceans before modern satellite positioning.
Explain the difference between nominal wages and purchasing power with a numerical example.
How can an auction reveal information about what buyers are willing to pay?
Compare a policy's intended incentives with its possible unintended consequences using a neutral example.

Write the opening of a mystery story set in an empty train station during a summer thunderstorm.
Draft a polite email asking a professor for an extension after an unexpected scheduling conflict.
Summarize this passage in plain language: A wetland stores excess rainfall, slows runoff, and filters some pollutants, but its capacity varies with soil and vegetation.
Create a short dialogue between two friends who disagree about whether to take a risky job offer.
Turn the following notes into a coherent paragraph: missed bus; heavy rain; neighbor offered ride; arrived just in time.
Write a product description for a reusable water bottle that avoids exaggerated environmental claims.
Explain the rules of chess to a beginner who has never seen the board, starting with the objective.
Plan a low-cost weekend activity schedule for a family with a child who enjoys science and nature.
A customer says a package arrived damaged. Write a helpful response without promising a refund before checking the policy.
Describe a quiet library through sounds, smells, and small visual details, without using the word peaceful.
Give constructive feedback on this sentence: The project was good and things went well because everyone did stuff.
Make a short checklist for preparing a presentation when the room's projector may not work.
Write a fictional conversation between an astronaut and a botanist planning the first greenhouse on Mars.
Help me decide how to divide a weekend between errands, exercise, and studying without making the schedule rigid.
Rewrite this message to sound professional but warm: Hey, just checking you saw my note. Need an answer soon.
Explain how to cook lentils for someone who has never prepared dried legumes before.
Propose three interview questions that reveal how a teammate responds when requirements change suddenly.
Compose a short science-fiction scene in which a city temporarily loses all digital clocks.
Compare two ways to organize personal notes: topic folders and interconnected links. Give practical pros and cons.
Create a simple outline for a five-minute talk about why curiosity helps people learn new skills.
PROMPTS
python3 - <<'PY'
import json
import hashlib
from pathlib import Path

root = Path("data/prompts")
raw = (root / "history_train_diverse_200_v1.txt").read_text()
blocks = raw.strip().split("\n\n")
categories = [
    "computer_systems", "programming_algorithms", "networks_security",
    "data_machine_learning", "physics_engineering", "biology_health",
    "earth_environment", "math_reasoning", "economics_history_society",
    "writing_creative_everyday",
]
assert len(blocks) == len(categories) == 10, len(blocks)
by_category = {}
for category, block in zip(categories, blocks):
    prompts = [s.strip() for s in block.splitlines() if s.strip()]
    assert len(prompts) == 20, (category, len(prompts))
    by_category[category] = prompts

# Round-robin ordering keeps 8/24/100/200-prefix subsets broad.
rows = []
for i in range(20):
    for category in categories:
        rows.append({
            "id": f"history_{len(rows) + 1:03d}",
            "category": category,
            "prompt": by_category[category][i],
        })
normalize = lambda s: " ".join(s.casefold().split())
train = {normalize(r["prompt"]) for r in rows}
assert len(rows) == len(train) == 200
checked=[]
for path in sorted(root.glob("*eval*.jsonl")):
    prompts = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        prompts.append(item["prompt"] if isinstance(item, dict) else item)
    assert train.isdisjoint({normalize(s) for s in prompts}), f"Prompt overlap: {path}"
    checked.append(path.name)
output = root / "history_train_diverse_200_v1.jsonl"
assert not output.exists(), f"File already exists: {output}"
blob = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
output.write_text(blob)
print(f"Created {output} with {len(rows)} prompts across {len(categories)} categories")
print(f"Exact overlap checks passed: {checked}")
print(f"SHA256: {hashlib.sha256(blob.encode()).hexdigest()}")
PY
