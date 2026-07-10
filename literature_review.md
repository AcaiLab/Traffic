# Research Project Context

### (1) Traffic audio monitoring
### (2) Audio foundation models
### (3) Multi-task learning

---

# Literature Review

### Road Traffic Monitoring in Smart Cities using Audio Surveillance based on Type-2 Fuzzy Sets (1)
https://ieeexplore.ieee.org/document/11212496
The paper talks about using artificial intelligence to detect anomalous sound events in road traffic monitoring (like car accidents) using audio data. They tagged anomaly sounds as car crashes, tires skidding, and hard braking. The authors of the paper trained a Variational Autoencoder on normal sounds and then flagged a certain audio clip as anomalous if the reconstruction error was greater than the fixed threshold. However, this doesn't work that well because the background noise of normal traffic often gets in the way and makes the error signal too ambiguous. Instead, the authors proposed an improvement by letting the model express uncertainty instead of concrete binary answers. They used an interval type-2 fuzzy set and a decision rule to pick out the more confident class. This allowed their model to jump from 77% accuracy to 95% accuracy.

### MELAUDIS: A Large-Scale Benchmark Acoustic Dataset For Intelligent Transportation Systems Research (1)
https://www.nature.com/articles/s41597-025-04689-3#Sec8
This paper introduces a large urban acoustic data set that was collected on 10 different streets in Melbourne in 20 different locations. The data sampled streets with varied traffic situations, weather conditions, and lane configurations. This dataset was also sorted through and clearly labeled, with over 1200 hours of manual labor spent in doing so, helping the vehicle-type classification to increase from 65.1% to 82.84%. The three tasks of vehicle detection, traffic status, and vehicle type are all tested with log-mel spectrograms that are input into a modified VGGNet-style CNN.

### Talking Turns: Benchmarking Audio Foundation Models on Turn-Taking Dynamics (2)
https://arxiv.org/abs/2503.01174
This paper evaluates audio foundation models such as Moshi and a Whisper+GPT-4o cascade on conversational turn-taking and basically whether they understand the standard flow that comes with intentional pauses, interruptions, and such in discussions. What was noticed was how they lacked in recognizing backchannels. The paper introduced a supervised “judge” model, which was built with a pretrained Whisper encoder that works to predict turn-taking events from audio chunks.

On the topic of multi-task learning, while the paper’s main contribution used single-task supervised learning, the paper discussed prior multi-task learning work by other researchers on Voice Activity Projection (VAP) models to predict multiple turn-taking behaviors simultaneously with voice activity projection and voice activity detection.

### Multitask Learning 1997–2024: Part I Fundamentals (3)
https://hdsr.mitpress.mit.edu/pub/7fcc3jhv/release/2
This paper covers multitask learning over three decades. The idea of multitask learning is training a single model on several related tasks, which is more efficient than training separate models for each task. The authors discuss early traditional methods that used regularization to force these models to share structure, neural networks that use feature fusion or mixture-of-experts to be more flexible when sharing learned features, and pretrained foundation models, where a large pretrained model is prompted to handle many tasks without the need for task-specific architectures.
