import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Konfigurasi halaman
st.set_page_config(page_title="Sistem Rekomendasi Film", layout="wide")

# Fungsi untuk mengolah data (Caching agar cepat)
@st.cache_resource
def prepare_data():
    # MEMBACA FILE KECIL (Pastikan file ini ada di GitHub)
    df = pd.read_csv('movies_kecil.csv')
    
    # Isi data kosong jika ada
    df['cast'] = df['cast'].fillna('')
    df['director'] = df['director'].fillna('')
    
    # Gabungkan metadata untuk pencarian
    df['metadata'] = df['cast'] + ' ' + df['director']
    
    # Model 1: TF-IDF
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['metadata'])
    sim_tfidf = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Model 2: CountVectorizer
    count = CountVectorizer(stop_words='english')
    count_matrix = count.fit_transform(df['metadata'])
    sim_count = cosine_similarity(count_matrix, count_matrix)
    
    return df, sim_tfidf, sim_count

st.title('🎬 Sistem Rekomendasi Film')
st.markdown("Pilih film dan temukan rekomendasi serupa dengan 2 model ML.")

try:
    # Load data
    movies, sim_tfidf, sim_count = prepare_data()

    # Navigasi Sidebar
    st.sidebar.header("Pengaturan")
    movie_list = movies['title'].values
    selected_movie = st.sidebar.selectbox("Pilih Film:", movie_list)
    
    model_option = st.sidebar.radio(
        "Pilih Model ML:",
        ('Model 1: TF-IDF', 'Model 2: CountVectorizer')
    )
    
    num_recommendations = st.sidebar.slider("Jumlah Rekomendasi:", 5, 20, 10)

    # Fungsi Rekomendasi
    def recommend(movie, similarity_matrix):
        idx = movies[movies['title'] == movie].index[0]
        distances = sorted(list(enumerate(similarity_matrix[idx])), reverse=True, key=lambda x: x[1])
        
        # Ambil list judul film
        return [movies.iloc[i[0]].title for i in distances[1:num_recommendations+1]]

    # Tombol Aksi
    if st.sidebar.button('Tampilkan Rekomendasi'):
        # Pilih matriks berdasarkan pilihan user
        sim_matrix = sim_tfidf if model_option == 'Model 1: TF-IDF' else sim_count
        results = recommend(selected_movie, sim_matrix)
        
        st.subheader(f"Rekomendasi Berdasarkan: {selected_movie}")
        st.write(f"Menggunakan {model_option}")
        
        # Tampilkan hasil dalam kolom
        cols = st.columns(2)
        for i, m in enumerate(results):
            with cols[i % 2]:
                st.info(f"**{i+1}. {m}**")

except Exception as e:
    st.error(f"Kesalahan: {e}. Pastikan file 'movies_kecil.csv' sudah diupload ke GitHub.")
