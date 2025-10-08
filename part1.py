import streamlit as st
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# --- App Configuration ---
st.set_page_config(layout="wide", page_title="Audio Sampling Analysis for Smart Assistant")

# --- Helper Function for FFT Analysis ---
def analyze_and_plot_spectrum(y, sr, title, ax):
    """Calculates and plots the frequency spectrum."""
    N = len(y)
    Y_fft = np.fft.fft(y)
    Y_mag_dB = 20 * np.log10(np.abs(Y_fft[:N//2]))
    f_axis = np.linspace(0, sr / 2, N // 2)

    ax.plot(f_axis, Y_mag_dB)
    ax.set_title(title)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_xlim(0, sr / 2)
    ax.grid(True)
    return Y_mag_dB

# --- Main Streamlit App ---

st.title("🎙️ Part A: Sampling Analysis for Smart Assistant")
st.markdown("Upload a short speech recording to investigate its characteristics and determine the optimal sampling rate.")

# File Uploader
uploaded_file = st.file_uploader("Choose a WAV or MP3 file", type=['wav', 'mp3'])

if uploaded_file is not None:
    # --- 1. Load and Standardize Audio ---
    # librosa.load can handle the BytesIO stream from st.file_uploader
    y_orig, sr_orig = librosa.load(uploaded_file, sr=None)
    st.sidebar.subheader("Original File Info")
    st.sidebar.write(f"Original Sample Rate: **{sr_orig} Hz**")
    st.sidebar.write(f"Duration: **{len(y_orig) / sr_orig:.2f} s**")
    
    # --- Audio Playback for Reference ---
    st.subheader("Reference Audio")
    st.audio(uploaded_file, format='audio/wav')
    
    # ======================================================================
    # Q1: Time Domain Analysis
    # ======================================================================
    st.header("1. Time Domain Analysis (Q1)")
    
    col1, col2 = st.columns(2)
    
    # Metrics
    duration = len(y_orig) / sr_orig
    peak_amplitude = np.max(np.abs(y_orig))
    rms_energy = np.sqrt(np.mean(y_orig**2))
    
    with col1:
        st.metric(label="Duration", value=f"{duration:.2f} s")
        st.metric(label="Peak Absolute Amplitude", value=f"{peak_amplitude:.4f}")
        st.metric(label="RMS Energy (Loudness)", value=f"{rms_energy:.4f}")
        
    # Waveform Plot
    with col2:
        fig_time, ax_time = plt.subplots(figsize=(6, 3))
        librosa.display.waveshow(y_orig, sr=sr_orig, ax=ax_time)
        ax_time.set_title('Waveform (Amplitude vs. Time)')
        ax_time.set_xlabel('Time (s)')
        ax_time.set_ylabel('Amplitude')
        st.pyplot(fig_time)

    st.markdown("""
    **Description (Time Domain):**
    * **Duration:** Indicates if the recording is a short phrase or a longer sentence.
    * **Amplitude/RMS:** Shows the signal's loudness. A low RMS suggests a quiet environment or distant speaker.
    * **Waveform:** Visually identifies speech segments (high activity) and silence/noise segments.
    """)

    # ======================================================================
    # Q2: Frequency Range & Sampling Rate Decision
    # ======================================================================
    st.header("2. Frequency Range and Sampling Rate (Q2)")
    
    col3, col4 = st.columns(2)
    
    with col3:
        # Initial Spectrum Plot
        fig_spec, ax_spec = plt.subplots(figsize=(6, 3))
        Y_orig_mag_dB = analyze_and_plot_spectrum(y_orig, sr_orig, 
                                                 f'Frequency Spectrum (Original, {sr_orig} Hz)', 
                                                 ax_spec)
        ax_spec.set_xlim(0, sr_orig / 2) # Show full Nyquist
        st.pyplot(fig_spec)
        
    with col4:
        st.markdown("### Decision based on Nyquist Theorem")
        
        # Estimate f_max (adjust slider based on your visual inspection of the plot)
        f_max_estimate = st.slider("Estimate Highest Significant Frequency ($f_{max}$)", 
                                   min_value=4000, max_value=20000, value=8000, step=1000)
        
        nyquist_min = 2 * f_max_estimate
        st.write(f"**Nyquist Minimum Sampling Rate ($2 \cdot f_{max}$):** **{nyquist_min} Hz**")
        
        # Choose the standard rate that meets the criterion
        f_s_chosen = 16000 if nyquist_min <= 16000 else 44100
        st.success(f"**Appropriate Sampling Rate ($f_s$): {f_s_chosen} Hz**")
        
        st.markdown(f"""
        **Justification:** The highest frequency component ($f_{max}$) is estimated at **{f_max_estimate} Hz**.
        According to the Nyquist theorem, the sampling rate must be at least **{nyquist_min} Hz**.
        We choose the standard **{f_s_chosen} Hz** as it satisfies this criterion, providing high-quality speech data essential for reliable recognition.
        """)

    # ======================================================================
    # Q3: Comparison of Sampling Rates
    # ======================================================================
    st.header("3. Reconstruction Quality Comparison (Q3)")
    st.markdown("Comparing three common sampling rates: Undersampled, Optimal, and Oversampled.")

    f_s_optimal = f_s_chosen
    f_s_undersample = 8000 if f_s_chosen > 8000 else f_s_chosen // 2 
    f_s_oversample = 44100 if f_s_chosen < 44100 else 48000

    rates_to_compare = {
        f"Undersampled ({f_s_undersample} Hz)": f_s_undersample,
        f"Optimal ({f_s_optimal} Hz)": f_s_optimal,
        f"Oversampled ({f_s_oversample} Hz)": f_s_oversample
    }
    
    # --- Visual Evidence Plot ---
    fig_comp, ax_comp = plt.subplots(figsize=(10, 5))
    
    for label, new_sr in rates_to_compare.items():
        # Resample only if necessary, use original data for the chosen rate
        if new_sr == sr_orig:
            y_resampled = y_orig
        else:
            y_resampled = librosa.resample(y_orig, orig_sr=sr_orig, target_sr=new_sr)
        
        analyze_and_plot_spectrum(y_resampled, new_sr, '', ax_comp)
    
    ax_comp.set_title("Frequency Spectra Comparison (Visual Evidence)")
    ax_comp.set_xlim(0, 20000)
    ax_comp.legend(rates_to_compare.keys())
    st.pyplot(fig_comp)
    
    # --- Quantitative & Justification ---
    st.subheader("Justification and Quantitative Measures")
    
    # Note: True quantitative measures like PESQ/SNR are complex. We use file size and aliasing potential as metrics.
    
    col5, col6, col7 = st.columns(3)
    
    with col5:
        st.info(f"**Undersampled ({f_s_undersample} Hz)**")
        st.error("**Effect:** Severe **Aliasing** (high frequencies fold back).")
        st.markdown("**Justification:** Fails the Nyquist criterion. Poor recognition quality.")
    
    with col6:
        st.success(f"**Optimal ({f_s_optimal} Hz)**")
        st.metric("Data Size Index", f"{f_s_optimal / 1000:.1f}x")
        st.markdown(f"**Justification:** Meets Nyquist, retains all essential speech data, and minimizes processing/storage cost. **Most suitable for the assistant.**")

    with col7:
        st.warning(f"**Oversampled ({f_s_oversample} Hz)**")
        st.metric("Data Size Index", f"{f_s_oversample / 1000:.1f}x")
        st.markdown("**Justification:** No quality benefit over the Optimal rate for speech, but significantly increases file size and computational load.")