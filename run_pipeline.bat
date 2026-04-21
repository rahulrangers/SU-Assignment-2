@echo off
setlocal enabledelayedexpansion

chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

set PROJECT_DIR=%~dp0
cd /d "%PROJECT_DIR%"
set VENV_DIR=%PROJECT_DIR%venv
if not exist "logs" mkdir logs
set LOG_FILE=logs\run.log

echo.
echo ============================================================
echo    Speech Understanding  PA-2  --  Pipeline Runner
echo ============================================================
echo   Project : %PROJECT_DIR%
echo   Log     : %LOG_FILE%
echo.

if not exist "original_segment.wav" (
    echo [ERROR] original_segment.wav not found in project root.
    goto :fatal
)
if not exist "student_voice_ref.wav" (
    echo [ERROR] student_voice_ref.wav not found in project root.
    goto :fatal
)
echo [OK]  Both audio files present.

echo.
echo [STEP 1]  Checking Python
where python >nul 2>&1
if errorlevel 1 ( echo [ERROR] python not found on PATH. & goto :fatal )
for /f "tokens=*" %%v in ('python --version 2^>^&1') do set PY_VER=%%v
echo [OK]  !PY_VER!

echo.
echo [STEP 2]  Virtual environment
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo   Creating venv ...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 ( echo [ERROR] venv creation failed. & goto :fatal )
    echo [OK]  venv created.
) else (
    echo [OK]  venv already exists.
)
call "%VENV_DIR%\Scripts\activate.bat"
echo [OK]  venv activated.

echo.
echo [STEP 3]  Installing dependencies
echo   Upgrading pip ...
python -m pip install --upgrade pip --quiet 2>> "%LOG_FILE%"
echo   Installing PyTorch ...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet 2>> "%LOG_FILE%"
if errorlevel 1 echo [WARN] PyTorch install issue -- see %LOG_FILE%
echo   Installing soundfile ...
pip install soundfile --quiet 2>> "%LOG_FILE%"
if errorlevel 1 ( echo [ERROR] soundfile install failed & goto :fatal )
echo   Installing core packages ...
pip install numpy scipy scikit-learn "transformers>=4.40.0" accelerate sentencepiece librosa tqdm requests matplotlib --quiet 2>> "%LOG_FILE%"
if errorlevel 1 ( echo [ERROR] Core packages failed & goto :fatal )
echo   Installing optional packages ...
pip install resemblyzer           --quiet 2>> "%LOG_FILE%"
pip install phonemizer            --quiet 2>> "%LOG_FILE%"
pip install epitran               --quiet 2>> "%LOG_FILE%"
pip install indic-transliteration --quiet 2>> "%LOG_FILE%"
pip install deepfilternet         --quiet 2>> "%LOG_FILE%"
pip install crepe                 --quiet 2>> "%LOG_FILE%"
pip install praat-parselmouth     --quiet 2>> "%LOG_FILE%"
pip install TTS                   --quiet 2>> "%LOG_FILE%"
pip install speechbrain           --quiet 2>> "%LOG_FILE%"
pip install IndicTransToolkit     --quiet 2>> "%LOG_FILE%"
echo [OK]  Dependencies ready.

echo.
echo [STEP 4]  Verifying imports
python -c "import torch, torchaudio, transformers, numpy, scipy, librosa, soundfile; print('torch:', torch.__version__); print('soundfile:', soundfile.__version__)"
if errorlevel 1 ( echo [ERROR] Import check failed. & goto :fatal )
echo [OK]  Imports verified.

echo.
rem ============================================================
rem  EXECUTION ORDER NOTE:
rem  Task 1.3 (Denoising) runs FIRST because Tasks 1.1 and 1.2
rem  both consume the denoised audio as input. Task numbering
rem  reflects assignment section numbers, not execution order.
rem ============================================================

echo ============================================================
echo [PART 1 / TASK 1.3]  Audio Denoising  (must run before 1.1 and 1.2)
echo ============================================================
python Part1_STT\task1_3_denoising.py --input original_segment.wav --output Part1_STT\denoised_segment.wav --no_dfn --lufs -23.0
if errorlevel 1 ( echo [ERROR] Denoising failed. & goto :fatal )
if not exist "Part1_STT\denoised_segment.wav" ( echo [ERROR] denoised_segment.wav not created. & goto :fatal )
echo [OK]  Part1_STT\denoised_segment.wav

echo.
echo ============================================================
echo [PART 1 / TASK 1.1a]  Train LID model  (skipped if lid_model.pt already exists)
echo ============================================================
if exist "Part1_STT\lid_model.pt" (
    echo [SKIP] Part1_STT\lid_model.pt already exists -- skipping training.
    echo        Delete it manually to retrain.
) else (
    echo   Training from scratch ...
    python Part1_STT\train_lid.py ^
        --hindi_dir   Part1_STT\data\hi\clips ^
        --english_dir Part1_STT\data\train-clean-100 ^
        --output      Part1_STT\lid_model.pt ^
        --epochs      8 ^
        --batch       16 ^
        --lr          0.001 ^
        --max_files   3000 ^
        --samples     4000
    if not exist "Part1_STT\lid_model.pt" (
        echo [WARN] Training did not produce lid_model.pt -- inference will use Whisper fallback.
    ) else (
        echo [OK]  lid_model.pt trained and saved.
    )
)

echo.
echo ============================================================
echo [PART 1 / TASK 1.1b]  Language Identification  (inference + accuracy vs ground truth)
echo ============================================================
python Part1_STT\task1_1_lid.py ^
    --audio        Part1_STT\denoised_segment.wav ^
    --model        Part1_STT\lid_model.pt ^
    --output       Part1_STT\lid_timestamps.json ^
    --mode         infer ^
    --ground_truth ground_truth.json
if not exist "Part1_STT\lid_timestamps.json" (
    echo [WARN] lid_timestamps.json not created.
) else (
    echo [OK]  Part1_STT\lid_timestamps.json
)

echo.
echo ============================================================
echo [PART 1 / TASK 1.2]  Constrained Whisper  (downloads ~3 GB first run)
echo ============================================================
python Part1_STT\task1_2_constrained_decoding.py --audio Part1_STT\denoised_segment.wav --model openai/whisper-large-v3 --ngram_path Part1_STT\ngram_lm.pkl --output Part1_STT\transcript.json --lm_lambda 0.3 --term_bonus 1.0
if not exist "Part1_STT\transcript.json" (
    echo [WARN] transcript.json not created.
) else (
    echo [OK]  Part1_STT\transcript.json
)
echo [OK]  Part 1 complete.

echo.
echo ============================================================
echo [PART 2 / TASK 2.1]  IPA Conversion
echo ============================================================
if not exist "Part1_STT\transcript.json" (
    echo [SKIP] Creating placeholder transcript.
    echo {"text": "This is a placeholder transcript."} > Part1_STT\transcript.json
)
python Part2_Phonetic\task2_1_ipa_conversion.py --transcript Part1_STT\transcript.json --output Part2_Phonetic\ipa_transcript.txt
if not exist "Part2_Phonetic\ipa_transcript.txt" (
    echo [WARN] ipa_transcript.txt not created.
) else (
    echo [OK]  Part2_Phonetic\ipa_transcript.txt
)

echo.
echo ============================================================
echo [PART 2 / TASK 2.2]  Translation to Maithili
echo ============================================================
python Part2_Phonetic\task2_2_translation.py --transcript Part1_STT\transcript.json --lid Part1_STT\lid_timestamps.json --output Part2_Phonetic\maithili_translation.txt --model ai4bharat/indictrans2-indic-indic-1B
if not exist "Part2_Phonetic\maithili_translation.txt" (
    echo [WARN] Creating placeholder Maithili translation.
    echo Yah ek parikshan achi. > Part2_Phonetic\maithili_translation.txt
) else (
    echo [OK]  Part2_Phonetic\maithili_translation.txt
)
echo [OK]  Part 2 complete.

echo.
echo ============================================================
echo [PART 3 / TASK 3.1]  Speaker Embedding
echo ============================================================
python Part3_TTS\task3_1_voice_embedding.py --audio student_voice_ref.wav --output Part3_TTS\speaker_embedding.npy --backend xvector --chunk 5.0
if errorlevel 1 ( echo [ERROR] Embedding failed. & goto :fatal )
if not exist "Part3_TTS\speaker_embedding.npy" ( echo [ERROR] speaker_embedding.npy not created. & goto :fatal )
echo [OK]  Part3_TTS\speaker_embedding.npy

echo.
echo ============================================================
echo [PART 3 / TASK 3.3]  TTS Synthesis + Prosody Warp  (downloads ~1 GB first run)
echo ============================================================
python Part3_TTS\task3_3_synthesis.py --text Part2_Phonetic\maithili_translation.txt --ref_wav student_voice_ref.wav --speaker_emb Part3_TTS\speaker_embedding.npy --source original_segment.wav --output output_LRL_cloned.wav --backend auto
if not exist "output_LRL_cloned.wav" (
    echo [WARN] output_LRL_cloned.wav not created.
) else (
    echo [OK]  output_LRL_cloned.wav
)
echo [OK]  Part 3 complete.

echo.
echo ============================================================
echo [PART 4 / TASK 4.1]  Anti-Spoofing  (EER computation)
echo ============================================================
rem Always pass bona_fide + spoof so EER is computed between them
if exist "output_LRL_cloned.wav" (
    python Part4_Adversarial\task4_1_anti_spoofing.py ^
        --mode       infer ^
        --audio      student_voice_ref.wav ^
        --model      Part4_Adversarial\cm_model.pt ^
        --feature    lfcc ^
        --bona_fide  student_voice_ref.wav ^
        --spoof      output_LRL_cloned.wav
) else (
    echo [WARN] output_LRL_cloned.wav not found. Running anti-spoofing without spoof file.
    python Part4_Adversarial\task4_1_anti_spoofing.py ^
        --mode       infer ^
        --audio      student_voice_ref.wav ^
        --model      Part4_Adversarial\cm_model.pt ^
        --feature    lfcc ^
        --bona_fide  student_voice_ref.wav
)
echo [OK]  Anti-spoofing done.

echo.
echo ============================================================
echo [PART 4 / TASK 4.2]  FGSM Adversarial Attack
echo ============================================================
set AUDIO_FOR_ADV=Part1_STT\denoised_segment.wav
if not exist "%AUDIO_FOR_ADV%" set AUDIO_FOR_ADV=original_segment.wav
python Part4_Adversarial\task4_2_adversarial_noise.py --audio %AUDIO_FOR_ADV% --lid_json Part1_STT\lid_timestamps.json --lid_model Part1_STT\lid_model.pt --output_dir Part4_Adversarial --eps_min 0.00001 --eps_max 0.1 --n_steps 25 --snr_target 40.0 --method fgsm
if not exist "Part4_Adversarial\adversarial_results.json" (
    echo [WARN] adversarial_results.json not created.
) else (
    echo [OK]  Part4_Adversarial\adversarial_results.json
)
echo [OK]  Part 4 complete.

echo.
echo ============================================================
echo   Output file manifest
echo ============================================================
call :report_file "original_segment.wav"
call :report_file "student_voice_ref.wav"
call :report_file "output_LRL_cloned.wav"
call :report_file "Part1_STT\denoised_segment.wav"
call :report_file "Part1_STT\lid_timestamps.json"
call :report_file "Part1_STT\ngram_lm.pkl"
call :report_file "Part1_STT\transcript.json"
call :report_file "Part2_Phonetic\ipa_transcript.txt"
call :report_file "Part2_Phonetic\maithili_translation.txt"
call :report_file "Part3_TTS\speaker_embedding.npy"
call :report_file "Part4_Adversarial\adversarial_results.json"
echo.
echo Pipeline finished.  Press any key to exit.
pause >nul
exit /b 0

:report_file
if exist "%~1" ( echo   FOUND    %~1 ) else ( echo   MISSING  %~1 )
exit /b 0

:fatal
echo.
echo [FATAL ERROR] Pipeline aborted.
pause
exit /b 1
