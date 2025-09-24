import os
import tempfile
import re
from decouple import config

import streamlit as st

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


os.environ['GOOGLE_API_KEY'] = config('GEMINI_API_KEY', default='')
persist_directory = 'db'


def get_embeddings():
    return OpenAIEmbeddings(
        model='nomic-ai/nomic-embed-text-v1.5',
        openai_api_key=config('OPENAI_API_KEY'),
        openai_api_base=config('OPENAI_API_BASE'),
        tiktoken_enabled=False,
        max_retries=3,
        request_timeout=120
    )


def process_pdf(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(file.read())
        temp_file_path = temp_file.name

    loader = PyPDFLoader(temp_file_path)
    docs = loader.load()
    os.remove(temp_file_path)

    text_spliter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200
    )
    chunks = text_spliter.split_documents(documents=docs)
    return chunks


def load_existing_vector_store():
    try:
        if os.path.isdir(persist_directory) and os.listdir(persist_directory):
            vector_store = Chroma(
                persist_directory=persist_directory,
                embedding_function=get_embeddings(),
                tenant='default_tenant',
                database='default_database',
            )
            return vector_store
    except Exception as e:
        st.error(f'Erro ao carregar banco: {e}')
        return None


def add_to_vector_store(chunks, vector_store=None):
    try:
        if vector_store:
            vector_store.add_documents(chunks)
        else:
            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=get_embeddings(),
                persist_directory=persist_directory,
                tenant='default_tenant',
                database='default_database',
            )
        return vector_store
    except Exception as e:
        st.error(f'Erro ao adicionar documentos: {e}')
        return vector_store


def ask_question(model, query, vector_store):
    if model == 'qwen':
        llm = ChatOpenAI(
            model='qwen/qwen3-1.7b',
            temperature=0.7,
            openai_api_key=config('OPENAI_API_KEY'),
            openai_api_base=config('OPENAI_API_BASE'),
        )
    elif model == 'gemini':
        llm = ChatGoogleGenerativeAI(
            model='gemini-2.5-pro',
            api_key=config('GEMINI_API_KEY'),
            temperature=0.7,
        )
    else:
        llm = ChatOpenAI(
            model=model,
            temperature=0.7,
            openai_api_key=config('OPENAI_API_KEY'),
        )

    retriever = vector_store.as_retriever()

    system_prompt = '''
    Responda somente em Português Brasileiro.
    Use o contexto para responder as perguntas de forma clara e direta, mas de forma descritiva.
    Se não encontrar informações suficientes no contexto, diga que não pode responder com base nos documentos fornecidos.

    **FORMATAÇÃO OBRIGATÓRIA:**
    - Use apenas markdown SIMPLES
    - **Negrito** para ênfase
    - *Itálico* para termos técnicos
    - Listas com - ou *
    - Tabelas simples com |
    - **NUNCA use tags HTML.

    Contexto: {context}
    '''

    messages = [
        ('system', system_prompt),
        ('human', '{input}')
    ]

    prompt = ChatPromptTemplate.from_messages(messages)

    question_answer_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=prompt,
    )

    chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=question_answer_chain,
    )

    response = chain.invoke({'input': query})
    answer = response.get('answer', '')

    answer = re.sub(r'</?(div|span)[^>]*>', '', answer)
    return answer


vector_store = load_existing_vector_store()

st.set_page_config(page_title='Chatbot Documentos', page_icon='🤖')
st.header('Chat com seus docs (RAG)')

with st.sidebar:
    st.header('Upload de Arquivos 📄')

    # Exibir status do banco
    if vector_store:
        st.success('✅ Banco de embeddings carregado!')
    else:
        st.warning('⚠️ Nenhum documento carregado')

    uploaded_files = st.file_uploader(
        'Faça o upload de arquivos PDF',
        type=['pdf'],
        accept_multiple_files=True,
    )

    if uploaded_files:
        with st.spinner('Processando documentos...'):
            all_chunks = []
            for uploaded_file in uploaded_files:
                chunks = process_pdf(uploaded_file)
                all_chunks.extend(chunks)

            vector_store = add_to_vector_store(
                chunks=all_chunks,
                vector_store=vector_store,
            )
            st.success(f'✅ {len(all_chunks)} chunks processados!')

    model_options = ['gemini', 'qwen', 'gpt-3.5-turbo', 'gpt-4', 'gpt-4o']
    select_model = st.selectbox('Selecione o modelo de IA', model_options)

    if select_model not in ['gemini', 'qwen']:
        st.warning(f'Modelo {select_model} requer chave API OpenAI')

    if st.button('Limpar Histórico de Chat'):
        st.session_state.messages = []
        st.success('Histórico limpo!')


if 'messages' not in st.session_state:
    st.session_state['messages'] = []

question = st.chat_input('Como posso ajudar?')

if vector_store and question:
    for message in st.session_state.messages:
        st.chat_message(message.get('role')).write(message.get('content'))

    st.chat_message('user').write(question)
    st.session_state.messages.append({'role': 'user', 'content': question})

    with st.spinner('Pensando...'):
        response = ask_question(
            model=select_model,
            query=question,
            vector_store=vector_store,
        )

        st.chat_message('ai').markdown(response)
        st.session_state.messages.append({'role': 'ai', 'content': response})
