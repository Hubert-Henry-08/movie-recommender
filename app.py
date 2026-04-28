import streamlit as st
import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Sistem Rekomendasi Film", layout="wide")

# Fungsi untuk mengolah data (Caching agar tidak lambat)
@st.cache_resource
def prepare_data():
    df = pd.read_csv('tmdb_5000_credits.csv')
    
    def get_director(crew):
        crew = ast.literal_eval(crew)
        for person in crew:
            if person['job'] == 'Director':
                return person['name'].replace(" ", "")
        return ''

    def get_cast(cast):
        cast = ast.literal_eval(cast)
        return ' '.join([i['name'].replace(" ", "") for i in cast[:3]])

    df['director'] = df['crew'].apply(get_director)
    df['cast'] = df['cast'].apply(get_cast)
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

try:
    movies, sim_tfidf, sim_count = prepare_data()

    st.sidebar.header("Pengaturan")
    movie_list = movies['title'].values
    selected_movie = st.sidebar.selectbox("Pilih Film:", movie_list)
    model_option = st.sidebar.radio("Pilih Model:", ('TF-IDF', 'CountVectorizer'))
    num_recommendations = st.sidebar.slider("Jumlah Rekomendasi:", 5, 20, 10)

    def recommend(movie, similarity_matrix):
        idx = movies[movies['title'] == movie].index[0]
        distances = sorted(list(enumerate(similarity_matrix[idx])), reverse=True, key=lambda x: x[1])
        return [movies.iloc[i[0]].title for i in distances[1:num_recommendations+1]]

    if st.sidebar.button('Tampilkan Rekomendasi'):
        sim_matrix = sim_tfidf if model_option == 'TF-IDF' else sim_count
        results = recommend(selected_movie, sim_matrix)
        
        st.subheader(f"Rekomendasi Berdasarkan {selected_movie}")
        cols = st.columns(2)
        for i, m in enumerate(results):
            with cols[i % 2]:
                st.info(f"**{i+1}. {m}**")

except Exception as e:
    st.error(f"Terjadi kesalahan saat memuat data: {e}")
