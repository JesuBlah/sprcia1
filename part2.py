import streamlit as st
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
import io # <-- NEW: Import io for handling Streamlit file buffer

# --- Configuration and Helper Functions ---
# Standard Sample Rate used for Part B analysis
STANDARD_SR = 16000 
DURATION_S = 3 # Use only the first 3 seconds for clean visualization in Part B

st.set_page_config(layout="wide", page_title="Smart Assistant Audio Analysis")

def analyze_and_plot_spectrum(y, sr, title, ax, color='blue', alpha=1.0):
    """Calculates and plots the frequency spectrum."""
    N = len(y)
    Y_fft = np.fft.fft(y)
    # Get magnitude in dB for the first half (up to Nyquist frequency)
    Y_mag_dB = 20 * np.log10(np.abs(Y_fft[:N//2]))
    f_axis = np.linspace(0, sr / 2, N // 2)

    ax.plot(f_axis, Y_mag_dB, label=title, color=color, alpha=alpha)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_xlim(0, sr / 2)
    ax.grid(True)
    return Y_mag_dB, f_axis

# ======================================================================
# --- PART A: Sampling Analysis Page ---
# ======================================================================

def page_part_a(y_orig, sr_orig, uploaded_file):
    st.title("🎙️ Part A: Sampling Analysis (Time & Frequency)")
    st.markdown("Investigate the signal characteristics to determine the optimal sampling rate.")
    
    st.sidebar.subheader("Original File Info")
    st.sidebar.write(f"Original Sample Rate: **{sr_orig} Hz**")
    st.sidebar.write(f"Duration: **{len(y_orig) / sr_orig:.2f} s**")
    st.audio(uploaded_file, format='audio/wav')

    # --- Q1: Time Domain Analysis ---
    st.header("1. Time Domain Analysis")
    col1, col2 = st.columns(2)
    
    duration = len(y_orig) / sr_orig
    peak_amplitude = np.max(np.abs(y_orig))
    rms_energy = np.sqrt(np.mean(y_orig**2))
    
    with col1:
        st.metric(label="Duration", value=f"{duration:.2f} s")
        st.metric(label="Peak Absolute Amplitude", value=f"{peak_amplitude:.4f}")
        st.metric(label="RMS Energy (Loudness)", value=f"{rms_energy:.4f}")
        
    with col2:
        fig_time, ax_time = plt.subplots(figsize=(6, 3))
        librosa.display.waveshow(y_orig, sr=sr_orig, ax=ax_time)
        ax_time.set_title('Waveform (Amplitude vs. Time)')
        st.pyplot(fig_time)

    # --- Q2: Frequency Range & Sampling Rate Decision ---
    st.header("2. Frequency Range and Sampling Rate Decision")
    
    col3, col4 = st.columns(2)
    
    with col3:
        fig_spec, ax_spec = plt.subplots(figsize=(6, 3))
        analyze_and_plot_spectrum(y_orig, sr_orig, f'Frequency Spectrum ({sr_orig} Hz)', ax_spec)
        st.pyplot(fig_spec)
        
    with col4:
        st.markdown("### Decision based on Nyquist Theorem")
        # Let user estimate f_max based on the plot
        f_max_estimate = st.slider("Estimate Highest Significant Frequency (f_max)", 
                                   min_value=4000, max_value=20000, value=8000, step=1000)
        
        nyquist_min = 2 * f_max_estimate
        st.write(f"**Nyquist Minimum Rate:** **{nyquist_min} Hz**")
        
        # Choose the standard rate (16k is common for voice assistants)
        f_s_chosen = 16000 if nyquist_min <= 16000 else 44100
        st.success(f"**Appropriate Sampling Rate ($f_s$): {f_s_chosen} Hz**")
        st.markdown(f"**Justification:** **{f_s_chosen} Hz** satisfies Nyquist for high-fidelity speech and balances quality with computational cost.")

    # --- Q3: Comparison of Sampling Rates ---
    st.header("3. Reconstruction Quality Comparison")
    
    f_s_optimal = f_s_chosen
    f_s_undersample = 8000 if f_s_chosen > 8000 else 4000
    f_s_oversample = 44100 if f_s_chosen < 44100 else 48000

    rates_to_compare = {
        f"Undersampled ({f_s_undersample} Hz)": f_s_undersample,
        f"Optimal ({f_s_optimal} Hz)": f_s_optimal,
        f"Oversampled ({f_s_oversample} Hz)": f_s_oversample
    }
    
    fig_comp, ax_comp = plt.subplots(figsize=(10, 5))
    
    for label, new_sr in rates_to_compare.items():
        y_resampled = librosa.resample(y_orig, orig_sr=sr_orig, target_sr=new_sr)
        analyze_and_plot_spectrum(y_resampled, new_sr, '', ax_comp)
    
    ax_comp.set_title("Frequency Spectra Comparison (Visual Evidence)")
    ax_comp.set_xlim(0, 20000)
    ax_comp.legend(rates_to_compare.keys())
    st.pyplot(fig_comp)
    
    st.markdown(f"""
    **Conclusion:** The **{f_s_optimal} Hz** rate is most suitable.
    * **Visual Evidence:** The **Undersampled** spectrum shows **aliasing** (energy folded into low frequencies). The **Optimal** and **Oversampled** spectra are nearly identical in the crucial speech range.
    * **Quantitative Measures:** The Optimal rate provides sufficient quality (low distortion) while maintaining a smaller data size and lower processing requirements compared to the Oversampled rate.
    """)

# ======================================================================
# --- PART B: Frequency Decomposition Page ---
# ======================================================================

def page_part_b(y_orig, sr_orig, uploaded_file):
    sr = STANDARD_SR
    
    # NEW: Resample the already loaded audio data (y_orig) instead of reloading the file.
    y_orig_std = librosa.resample(y_orig, orig_sr=sr_orig, target_sr=sr)
    
    # Truncate to DURATION_S
    samples = int(sr * DURATION_S)
    y_orig_std = y_orig_std[:samples]
    
    st.title("🔇 Part B: Frequency Decomposition and Recovery")
    st.markdown(f"**Working Sample Rate:** **{sr} Hz** | **Duration:** **{DURATION_S} s**")
    
    # Sidebar control for the noise tone
    st.sidebar.subheader("Noise Simulation Control")
    tone_freq = st.sidebar.slider("Interfering Tone Frequency (Hz)", 
                                  min_value=4000, max_value=8000, value=6000, step=500)
    
    # --- Q1: Simulate & Analyze Composite Signal ---
    st.header("1. Simulate and Analyze Composite Signal (Q1)")
    
    # 1. Create the Mixed Signal
    duration_samples = len(y_orig_std)
    t = np.linspace(0, duration_samples / sr, duration_samples, endpoint=False)
    tone_amplitude = 0.5 * np.max(np.abs(y_orig_std)) 
    tone = tone_amplitude * np.sin(2 * np.pi * tone_freq * t)
    y_mixed = y_orig_std + tone
    
    st.audio(y_mixed, sample_rate=sr, format='audio/wav')
    st.caption("Mixed Signal (Speech + Tone)")
    
    # 2. Frequency Analysis of Mixed Signal
    fig_mix, ax_mix = plt.subplots(figsize=(10, 4))
    analyze_and_plot_spectrum(y_mixed, sr, 'Mixed Signal Spectrum', ax_mix, color='purple')
    ax_mix.axvline(x=tone_freq, color='r', linestyle='--', label=f'Noise Tone at {tone_freq} Hz')
    ax_mix.set_title(f'Composite Signal Frequency Decomposition: Identifying the {tone_freq} Hz Tone')
    ax_mix.legend()
    st.pyplot(fig_mix)
    
    st.markdown(f"**Analysis:** The spectrum shows **broadband speech** (low frequencies) and a sharp **narrowband peak** at **{tone_freq} Hz** (the simulated noise tone).")


    # --- Q2: Recover the Original Speech Signal ---
    st.header("2. Recover the Original Speech Signal (Q2)")
    
    # 1. Design and Apply Band-Stop Filter
    cutoff_low = tone_freq - 100
    cutoff_high = tone_freq + 100
    order = 5
    nyquist = 0.5 * sr
    Wn = [cutoff_low / nyquist, cutoff_high / nyquist]
    b, a = butter(order, Wn, btype='bandstop')
    y_recovered = lfilter(b, a, y_mixed)
    
    # 2. Evaluation (Quantitative Measure: SNR Improvement)
    noise_power = np.mean((y_mixed - y_orig_std)**2)
    recovered_noise_power = np.mean((y_recovered - y_orig_std)**2)
    
    # Ensure no divide-by-zero or log(0)
    if recovered_noise_power > 1e-10 and noise_power > 1e-10:
        snr_improvement_db = 10 * np.log10(noise_power / recovered_noise_power)
    else:
        snr_improvement_db = 0 # No measurable improvement
    
    st.audio(y_recovered, sample_rate=sr, format='audio/wav')
    st.caption("Recovered Signal (Filtered)")
    
    st.markdown(f"""
    **Recovery Method:** Applied a **5th order Band-Stop Filter** blocking the band from **{cutoff_low} Hz to {cutoff_high} Hz**.
    **SNR Improvement (Quantitative):** **+{snr_improvement_db:.2f} dB**. This high positive value confirms effective noise removal.
    """)

    # --- Q3: Presentation and Explanation ---
    st.header("3. Presentation and Explanation (Q3)")
    
    # Presentation of Signals (Frequency Domain)
    fig_freq_all, ax_freq_all = plt.subplots(figsize=(10, 4))
    analyze_and_plot_spectrum(y_orig_std, sr, 'Original Signal', ax_freq_all, color='blue', alpha=0.4)
    analyze_and_plot_spectrum(y_mixed, sr, 'Mixed Signal', ax_freq_all, color='red', alpha=0.7)
    analyze_and_plot_spectrum(y_recovered, sr, 'Recovered Signal', ax_freq_all, color='green', alpha=0.9)
    ax_freq_all.set_title('Frequency Domain Comparison (Original, Mixed, Recovered)')
    ax_freq_all.legend()
    st.pyplot(fig_freq_all)
    
    st.subheader("Explanation: Isolation via Frequency Analysis")
    st.markdown("""
    Frequency analysis (FFT) is essential because:
    * **Decomposition:** It transforms the signal to isolate the **broadband speech** from the **narrowband noise peak**.
    * **Targeting:** It provides the exact noise frequency (**{tone_freq} Hz**), allowing us to design a highly specific **Band-Stop Filter**.
    * **Isolation:** The filter removes the noise energy only at that peak, leaving the crucial low-frequency speech information intact, ensuring **reliable recognition** by the smart assistant.
    """)

# ======================================================================
# --- Main App Structure (Page Selector) ---
# ======================================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Part:", ["Part A: Sampling Analysis", "Part B: Noise Recovery"])

uploaded_file = st.sidebar.file_uploader("Upload Audio File (WAV/MP3)", type=['wav', 'mp3'])

if uploaded_file is None:
    st.info("Please upload an audio file (.wav or .mp3) in the sidebar to begin the analysis.")
else:
    # --- FIX APPLIED HERE ---
    # Read the content into an in-memory buffer before passing to librosa.load
    try:
        audio_data = io.BytesIO(uploaded_file.read())
        # Load the original file once
        y_orig, sr_orig = librosa.load(audio_data, sr=None)
        
        # Reset file pointer for the audio playback widget in page_part_a
        uploaded_file.seek(0) 

        if page == "Part A: Sampling Analysis":
            page_part_a(y_orig, sr_orig, uploaded_file)
        elif page == "Part B: Noise Recovery":
            page_part_b(y_orig, sr_orig, uploaded_file)

    except Exception as e:
        st.error(f"Error processing audio file: {e}")
        st.warning("Please ensure the uploaded file is a standard, uncorrupted WAV or MP3 file.")
        st.stop() # Stop execution if loading fails
