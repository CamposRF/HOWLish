# HOWLish

HOWLish is a pretrained convolutional neuronal network that predicts the presence of wolf howls (*Canis lupus*, Linnaeus 1758) in 8kHz audio data. 

We developed HOWLish by fine-tuning [VGGish](https://github.com/tensorflow/models/tree/master/research/audioset/vggish) to a dataset of 50,137 hours of soundscapes recorded in the Iberia Peninsula, containing 1014 manually labelled howling events. 

HOWLish classifies short audio snippets (0.96 seconds) regarding the presence of wolf howls. For each snippet it predicts the presence (1) or absence (0) of a wolf howl. 

Evaluated on a test set with 5081 *wolf* and 36,198,705 *not-wolf* audio snippets, HOWLish achieved the following performance: 

<div align="center">

| Model  | Accuracy | Precision | Recall | Fall-out | F1-score | F2-score | AUC | PRC |
| ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| HOWLish  | .983  | .00618  | .772  | .0174  | .00508  | .0123  | .939  | .0897  |

<div align="left">

For a detailed description read [HOWLish: a CNN for automated wolf howl detection](https://zslpublications.onlinelibrary.wiley.com/doi/10.1002/rse2.70024).

HOWLish can be downloaded: 
- [here](https://drive.google.com/file/d/1wHqiaWdeGUT0kIDUfsVXIuW46tNc20xE/view?usp=drive_link) for the TensorFlow SavedModel format; 
- [here](https://drive.google.com/file/d/1zcGcQu3uZna98U8OAzs_buvjUTEKXu8W/view?usp=drive_link) for the frozen graph format; 

## Contents
- [Detection Pipeline](#detection-pipeline)
  - [Usage v1.0.0](#usage-v100)
  - [Data structure](#data-structure)
- [The Nuremberg update - December 2026](#the-nuremberg-update---december-2026)
- [Credits](#credits)

## Detection Pipeline

We developed a detection pipeline to deploy HOWLish to field operations. Its original version (1.0.0) has the following flow: 

1) Recorded soundscapes (.WAV) get segmented into 0.96s long audio examples and each sample normalized to fall within the range (-1.0, +1.0);
2) HOWlish predicts whether each example is *not-wolf* or *wolf* (continuous prediction value between 0 and 1, respectively);
3) Prediction values get averaged by a moving window of size **W**;
4) Windows with average prediction values higher than a threshold of value **T** are selected;
5) 110 seconds of sound around the retained windows are exported as sound segments potentially containing wolf howls.


<div align="center">

<img width="1705" alt="DetectionPipelineScheme" src="https://github.com/user-attachments/assets/8d4675da-716a-4a64-a66a-f4f0d9b615ce">

<div align="left">


We performed a sensitivity analysis to window size (W) and exclusion threshold (T) on the pipeline’s ability to retrieve howling events from the test set (n = 175 howling events), and found W = 3 and T = 0.9 to be optimal operating conditions for our operations.

### Usage v1.0.0

Here is one way you can deploy HOWLish v1.0.0 (the original release) with python: 

[Youtube guide (MAC OS)](https://www.youtube.com/watch?v=AOrImhGuMBg)    ||   [Youtube guide (Windows)](https://youtu.be/jbUwlCPOsro)

1) Download and install [miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install).
2) Download the [v1.0.0 release](https://github.com/CamposRF/HOWLish/releases#release-v1.0.0), the [frozen graph](https://drive.google.com/file/d/1Sdt5TwN-OteMp7fV7ub9G109d-dSo8du/view?usp=sharing), and the [toy dataset](https://drive.google.com/file/d/1uxuWrNfPz-IgfRJ-XIGDpsLe_9ghIzW6/view?usp=drive_link);
3) Create and activate a conda environment with python installed;
```
conda create -n HOWLish310 python=3.10
```
```
conda activate HOWLish310 
```
4) Install the libraries needed to run our scripts, as specified on the `requirements.txt` file;
```
pip install -r requirements.txt
```
5) Open the `HOWLish_pipeline.py` script;
6) Add path to the frozen model model file on line 19;
```python
path_to_howlish_frozen = r"C:\Users\you\Downloads\v100\HOWLish_fg_100.pb" #example
```
7) Add path to input folder on line 22;
```python
source_folder =  r"C:\Users\you\Downloads\v100\toy_data\input" #example
```
8) Add path to output folder on line 23;
``` python
save_folder = r"C:\Users\you\Downloads\v100\toy_data\output" #example
```
9) Save the `HOWLish_pipeline.py` script;
10) Run the `HOWLish_pipeline.py` script;
```
python HOWLish_pipeline.py
```

### Data structure 

The pipeline assumes the .WAV files to be processed are stored in nested sub-folders inside the input folder directory: 

```
Input folder/
├─ Campaign-1/
│  ├─ example-A.wav
│  ├─ example-B.wav
├─ Campaign-2/
│  ├─ example-C.wav
│  ├─ example-D.wav
│  ├─ example-E.wav

```
It then creates a mirrored folder structured inside the output folder directory with the results:
```
Output folder/
├─ Campaign-1/
│  ├─ Campaign-1_log.csv  
├─ Campaign-2/
│  ├─ example-D_0000_9999.wav
│  ├─ example-D_0000_9999.wav
│  ├─ example-D_0000_9999.wav
│  ├─ example-D_0000_9999.wav
│  ├─ example-D_0000_9999.wav
│  ├─ Campaign_2_log.csv 

```
The log file documents the time needed to process the files inside a given folder and the settings used. Output files are named in the following way: 

```
(original name)_(time in minutes and seconds (mmss) when the clip starts)_(prediction value).wav
```

The toy dataset is structured accordingly: in it you will find a input folder with a sub-folder with 2 .WAV files collected in the North of Portugal, and an output folder with a sub-folder with the expected results for those 2 .WAV files (release v1.0.0, W = 3 and T = 0.90). 

The pipeline assumes by default that input data has a sampling rate of 8000 Hz - v1.0.x converts any sample rate from provided data to 8 kHz and cuts clips at the original rate. You can adjust the short time Fourier transform on `vggish_params.py`. 

For mode details on how we handled pre-tranformation of input data read [HOWLish: a CNN for automated wolf howl detection](https://zslpublications.onlinelibrary.wiley.com/doi/10.1002/rse2.70024).

## The Nuremberg update - December 2026

LLMs are predicting most of what we see and hear these days. Surrounded by overly excited friends (and father), I had the late realization that HOWLish too stood to benefit from the generative power of modern AI agents; particularly in terms of optimization of the deployment pipeline.

In November 2026 I provided Claude Opus 5.5 the script <code>HOWLish_pipeline.py</code> from HOWLish release v1.0.0 and, with some context, I prompted it to look for ways to improve inference time. It identified that 1) the GPU should be taking 512–2048 examples (batch inference) instead of 1 (my bad);  2) CPU should be running parallelized tasks and concurrently with GPU; and 3) I was reading each WAV file twice. Changes implemented, the inference time of the case study data went from 29827 to 5877 seconds, about 5x faster. These changes were released under HOWLish v1.0.1.

I obviously drifted from that success into the thought of handing Claude the full task of automating wolf howl detection – after all, why value the PhD time I dedicated to the task. At the beginning of December I had a 5-day trip to Nuremberg that struck me as a convenient chance to give Claude full access to my workstation to try and beat HOWLish. The task: developing a lightweight DNN that could beat HOWLish recall, while having a lower false positive rate and lower inference time. I provided it with all the scripts I used to develop HOWLish, all the data I trained HOWLish with and all the data I have since processed with HOWLish. This later being a key source of confounding sources of signals that HOWLish has been misidentifying as wolf howls. I completely isolated in an offline disk a significant portion of the dataset (and respective labels) for testing, including the HOWLish original holdout dataset used for the ‘case study’ section of the manuscript. It had 5 days and could use all the credits I had on my pro subscription (~ €20/month).

Claude beat HOWLish with a bespoke convolutional recurrent neural network – 3 in fact, that get averaged into one final score - of around 1.29 million parameters (HOWLish has 72 million). It processes the case-study data in ~ 730 seconds, with a recall of 0.99 and a false positive rate of 0.11 - against HOWLish’s 5878 s, 0.81, 1.44, respectively. I did no testing beyond running and checking the case-study data. I predict I will only be able truly test it out when the new sampling season begins next year (May-ish 2027). For now I’ll make it available to whoever wants to use it as HOWLish-E e1.0.0 - ‘E’ of experimental. There is further documentation within the release.

| Release | Events recovered | Clips exported | False positives per hour | Inference time |
| -- | -- | -- | -- | -- |
| v1.0.0 | 65 (81%) | 5,519 | 1.44 | 8 h 17 min |
| v1.0.1 | 65 (81%) | 5,519 | 1.44 | 1 h 38 min |
| e1.0.0 | 79 (99%) | 504 | 0.11 | 12 min |

<img width="953" height="416" alt="image" src="https://github.com/user-attachments/assets/36cde501-1cfb-4bd8-b85b-362d61e90b27" />

Fig - The event that escaped detection.

I did run into a new issue with HOWLish v1.0.0 this year (2026): deer rut. For the first time I got the chance to sample in an area where red deer is present in Portugal, during rut season, and discovered HOWLish flags every single rut call as a wolf howl. This was expected provided the model was not trained with data containing red deer vocalizations. In practice, HOWLish was producing 4000 – 5000 clips per campaign deployed within deer territory that significantly increased the time I had to spent on quantity control this season...  HOWLish-E seemingly handles this data a little better, turning 5000 clips into 700, but further testing is needed.

In sum, these changes struck me as significant enough to be worthy having them here for anyone to use. There is undoubtedly still progress to be made, that I hope I will get to as soon as I manage to wrap up my PhD. In the meantime, happy howl hunting! Rafael 


## Credits
The detection pipeline makes use of preprocessing scripts from the original [VGGish repository](https://github.com/tensorflow/models/tree/master/research/audioset/vggish), all licensed under Apache License 2.0. We documented all changes to these scripts and included a link to the original version. 

All data used to develop HOWLish was recorded between 2020 and 2024 in the Iberia Peninsula and is deposited, along with the associated manual annotations, in the Natural Sounds Archive of the Museum of Natural History and Sciences, University of Lisbon, Portugal. For access please email the archive curator (paulo-marques@edu.ulisboa.pt) and the collections head (geral@museus.ulisboa.pt).
