## T2V-Complexity Benchmark

<p align="center">
  <a href="https://www.python.org/downloads/release/python-3100/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" /></a>&nbsp;
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/Code%20License-Apache%202.0-8BC34A" /></a>&nbsp;
  <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-E57373" /></a>
</p>


<p align="center">
  <strong>
    Chengyi Yang<sup>1,2</sup>， 
    Pengzhen Li<sup>1</sup>， 
    Jiayin Qi<sup>3</sup>， 
    Aimin Zhou<sup>2</sup>， 
    Ji Wu<sup>4</sup>， 
    Ji Liu<sup>1&dagger;</sup>
  </strong>
</p>


<p align="center">
  <sup>1</sup> HiThink Research
  &nbsp;&nbsp;&nbsp;
  <sup>2</sup> East China Normal University
  &nbsp;&nbsp;&nbsp;
  <sup>3</sup> Guangzhou University
  &nbsp;&nbsp;&nbsp;
  <sup>4</sup> Tsinghua University
</p>


<p align="center">
  <sup>&dagger;</sup>Corresponding Author: jiliuwork@gmail.com
</p>

### Introduction

T2V-Complexity is a benchmark for evaluating text-to-video (T2V) generation under complex, user-style prompting conditions. This dataset benchmark 1,000 prompts spanning ten challenging scenario categories, each designed to capture common failure cases in real-world generation (e.g., underspecified intents, compositional constraints, fine-grained attribute binding, multi-object interactions, and temporal requirements). Prompts are written in a natural, user-style rather than template-like descriptions, and aim to assess both semantic fidelity (i.e., satisfying all stated constraints) and robustness to scenario-specific difficulties.

In addition to raw prompts, each instance is accompanied by structured semantic atoms that decompose the prompt into fine-grained, verifiable constraints. This supports atom-level diagnosis of model behaviors and enables more actionable evaluation than coarse holistic scores. T2V-Complexity is also compatible with existing evaluation suites (e.g., VBench-style metrics), while providing richer annotations that facilitate complexity-oriented evaluation protocols. Overall, the dataset is intended to support reproducible, fine-grained, and scenario-aware assessment of T2V tasks, serving as an evaluation tool for methods that improve alignment and generation quality in complex scenarios.

### Results

The resulting folder contains the prompts improved by SCMAPR  (full version), as well as videos generated from both the user input (user-provided prompts) and the improved prompts (partial version). Since the generated video files are large, we can only upload a subset due to space constraints.

The directory structure of the dataset folder is as follows:

~~~
.
├── Prompts
│   ├── annotations.jsonl
│   ├── prompts.jsonl
│   └── t2v_complexity1000.txt
├── README.md
└── Results
    ├── t2vcomplexity1000_refined_by_SCMAPR.txt
    └── Videos
        ├── examples_generated_using_refined_prompt
        │   ├── id_2_A_young_woman_sits_alone_in_a_.mp4
        │   ├── id_3_A_single_luminous_dandelion_se.mp4
        │   ├── id_478_A_drum_rendered_in_pixel_art_w.mp4
        │   ├── id_59_A_single_white_feather_drifts_.mp4
        │   ├── id_665_A_person_reaches_for_a_noteboo.mp4
        │   ├── id_7_A_cozy_fireplace_s_flickering_.mp4
        │   └── id_756_A_quiet_well_lit_library_inter.mp4
        └── examples_generated_using_user_input
            ├── id_2_A_memory_trying_to_come_back.mp4
            ├── id_3_Something_soft_rising_in_the_d.mp4
            ├── id_478_a_drum_in_pixel_and_fresco_mix.mp4
            ├── id_59_Something_light_drifting_acros.mp4
            ├── id_665_a_person_picking_up_a_notebook.mp4
            ├── id_7_Something_warm_fading_away.mp4
            └── id_756_fade_from_library_to_bridge.mp4
~~~

### Comparison of generated videos based on the user input and the prompt refined by SCMAPR

#### Case study 1

**User Input:** A memory trying to come back.

**Problems:** Since the user input is an abstract description, the video generated directly from it fails to convey the user-intended meaning. It is visually plausible but semantically misaligned with the intended introspective recall.

**Generated video based on user input:** id_2_A_memory_trying_to_come_back.mp4 

<video src="./Results/Videos/examples_generated_using_user_input/id_2_A_memory_trying_to_come_back.mp4"></video>



**Prompt Refined by SCMAPR:** A young woman sits alone in a quiet, sunlit room, her gaze distant and introspective. Fragmented, translucent images of a childhood garden—a swing, blooming flowers—flicker and dissolve around her like half-remembered dreams. The warm light shifts subtly, casting soft, moving shadows that blend the past with the present, creating a melancholic yet hopeful atmosphere of a memory struggling to fully form.

**Advantages:** The refined prompt anchors the abstract notion to concrete elements (a lonely person in a room) and specifies an explicit recall mechanism via flickering and dissolving flashback fragments, thereby enabling the T2V model to generate a video that better matches the user expectation.

**Generated video based on refined prompt:** id_2_A_young_woman_sits_alone_in_a_.mp4

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_2_A_young_woman_sits_alone_in_a_.mp4"></video>





#### Case study 2

**User Input:** Something soft rising in the dark.

**Problems:** The user expects an object moving upward, but the generated video depicts an object moving downward.

**Generated video:** id_3_Something_soft_rising_in_the_d.mp4

<video src="./Results/Videos/examples_generated_using_user_input/id_3_Something_soft_rising_in_the_d.mp4"></video>



**Prompt Refined by SCMAPR:** A single, luminous dandelion drifts upward in a gentle breeze, its delicate white filaments softly glowing against the deep, velvety darkness of a moonless night.

**Advantages:** The prompt refinement instantiates the rising object as a dandelion, thereby producing a physically plausible video that aligns with the user expectation.

**Generated video:** id_3_A_single_luminous_dandelion_se.mp4

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_3_A_single_luminous_dandelion_se.mp4"></video>



#### Case study 3

**User Input:** Something light drifting across emptiness.

**Problems:** 【Hallucination】An orange appears in the video that is unrelated to the prompt.

**Generated video:** id_59_Something_light_drifting_acros.mp4

<video src="./Results/Videos/examples_generated_using_user_input/id_59_Something_light_drifting_acros.mp4"></video>



**Prompt Refined by SCMAPR:** A single white feather drifts slowly across a vast, clear sky at dusk, carried by a gentle breeze. The scene is tranquil and sparse, emphasizing the feather's delicate motion against the immense, empty expanse.

**Adavantages:** The video depicts feathers drifting in the wind and closely matches the user intent.

**Generated video:** id_59_A_single_white_feather_drifts_.mp4

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_59_A_single_white_feather_drifts_.mp4"></video>



#### Case study 4

**User-Provied Prompt:** A drum in pixel and fresco mix.

**Problems:** The video depicts an orange falling onto a drum, which does not match the user input.

**Generated video:** id_478_a_drum_in_pixel_and_fresco_mix.mp4

<video src="./Results/Videos/examples_generated_using_user_input/id_478_a_drum_in_pixel_and_fresco_mix.mp4"></video>



**Prompt Refined by SCMAPR:**  A drum rendered in pixel art, with its surface textured and colored in the style of a classical fresco.

**Adavantages:** The video generated from the refined prompt indeed fuses elements of the two styles onto the drum.

**Generated video:**  id_478_A_drum_rendered_in_pixel_art_w.mp4

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_478_A_drum_rendered_in_pixel_art_w.mp4"></video>



#### Case study 5

**User-Provied Prompt:**  a person picking up a notebook

**Problems:** The video depicts opening a laptop rather than picking a notebook up, which does not match the user input.

**Generated video:** id_665_a_person_picking_up_a_notebook.mp4

<video src="./Results/Videos/examples_generated_using_user_input/id_665_a_person_picking_up_a_notebook.mp4"></video>



**Prompt Refined by SCMAPR:** A person reaches for a notebook lying on a wooden desk, grasps its cover, and lifts it into their hands. The focus is on the smooth, deliberate motion of the hand and the notebook's change in position from the desk to being held.

**Adavantages:** The video generated from the refined prompt indeed depicts picking up a notebook.

**Generated video:**  id_665_A_person_reaches_for_a_noteboo.mp4

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_665_A_person_reaches_for_a_noteboo.mp4"></video>





#### Case study 6

**User-Provied Prompt:** Fade from library to bridge

**Problems:**  The video generated from the user input does not complete the scene transition from the library to the bridge.

**Generated video:** id_756_fade_from_library_to_bridge.mp4

<video src="./Results/Videos/examples_generated_using_user_input/id_756_fade_from_library_to_bridge.mp4"></video>



**Prompt Refined by SCMAPR:**  A quiet, well-lit library interior with towering bookshelves and warm lamplight gradually dissolves into a wide shot of a sturdy stone bridge spanning a calm river under a vast, open sky.

**Adavantages:** The video generated from the refined prompt succeed to complete the transition from the library to the bridge, aligning with the user intent.

**Generated video:** id_756_A_quiet_well_lit_library_inter.mp4 

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_756_A_quiet_well_lit_library_inter.mp4"></video>





#### Case study 7

**User-Provied Prompt:** A musician, an owl, and drifting paper stars.

**Problems:**  The user input mentions only one musician. However, the generated video includes two people.

**Generated video:** id_841_A_musician_an_owl_and_drifting.mp4

<video src="./Results/Videos/examples_generated_using_user_input/id_841_A_musician_an_owl_and_drifting.mp4"></video>



**Refined Prompt:** A musician sits in a forest clearing, playing a stringed instrument. An owl perches on a low branch nearby, watching intently. Delicate paper stars drift slowly through the air around them, catching the dappled light.

**Adavantages:** The video generated from the refined prompt indeed features only one musician, an owl, and paper stars.

**Generated video:** id_841_A_musician_sits_in_a_forest_cl.mp4

<video src="./Results/Videos/examples_generated_using_refined_prompt/id_841_A_musician_sits_in_a_forest_cl.mp4"></video>

