# Local QA Chatbot

A local Question-Answering chatbot built with LangChain, FAISS, OpenAI, and Streamlit. This application uses Retrieval-Augmented Generation (RAG) to answer questions based on a downloaded dataset.

## Features

- 🤖 **Automated Dataset Download**: Automatically downloads and processes the QA dataset
- 🔍 **Vector Search**: Uses FAISS for efficient similarity search
- 💬 **Interactive UI**: Clean Streamlit interface for asking questions
- 🧠 **RAG Architecture**: Retrieval-Augmented Generation for accurate answers
- ⚡ **Caching**: Smart caching to avoid reprocessing on subsequent runs
- 📊 **Source Documents**: View the source documents used for each answer

## Architecture

The application uses a RAG (Retrieval-Augmented Generation) pipeline:

1. **Data Loading**: Downloads QA dataset from HuggingFace
2. **Preprocessing**: Combines questions and answers, splits into chunks
3. **Embedding**: Creates vector embeddings using OpenAI's embedding model
4. **Vector Store**: Stores embeddings in FAISS for fast similarity search
5. **Retrieval**: Retrieves relevant context based on user questions
6. **Generation**: Uses OpenAI LLM to generate answers from retrieved context

## Prerequisites

- Python 3.8 or higher
- OpenAI API key
- Internet connection (for initial dataset download)

## Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd qa_project
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   
   Or install manually:
   ```bash
   pip install langchain langchain-community langchain-classic langchain-text-splitters openai sentence-transformers faiss-cpu streamlit datasets python-dotenv
   ```

5. **Create `.env` file**:
   Create a `.env` file in the project root with your OpenAI API key:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Usage

1. **Start the Streamlit app**:
   ```bash
   streamlit run qa_app.py
   ```

2. **Access the app**:
   The app will automatically open in your browser at `http://localhost:8501`

3. **First Run**:
   - The first run will take several minutes as it:
     - Downloads the dataset (~300MB)
     - Processes all Q&A pairs
     - Creates embeddings (requires OpenAI API calls)
     - Builds the FAISS vector index
   - Subsequent runs will be much faster due to caching

4. **Ask Questions**:
   - Enter your question in the input box
   - The app will search the dataset and provide an answer
   - View source documents by expanding the "View source documents" section

## Project Structure

```
qa_project/
├── qa_app.py          # Main Streamlit application
├── .env               # Environment variables (not in git)
├── .gitignore         # Git ignore file
├── README.md          # This file
├── requirements.txt   # Python dependencies
└── venv/             # Virtual environment (not in git)
```

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required)

### Customization

You can modify the following parameters in `qa_app.py`:

- **Chunk Size**: `chunk_size=500` (line 67)
- **Chunk Overlap**: `chunk_overlap=50` (line 68)
- **Retrieval Count**: `search_kwargs={"k": 3}` (line 89)
- **LLM Model**: `model="gpt-3.5-turbo"` (line 42)
- **Temperature**: `temperature=0` (line 42)

## Technologies Used

- **LangChain**: Framework for building LLM applications
- **FAISS**: Facebook AI Similarity Search for vector storage
- **OpenAI**: For embeddings and language model
- **Streamlit**: Web interface framework
- **HuggingFace Datasets**: For dataset loading
- **Python-dotenv**: For environment variable management

## Troubleshooting

### API Key Not Found
- Ensure `.env` file exists in the project root
- Check that the file format is correct: `OPENAI_API_KEY=your_key_here`
- Verify there are no extra spaces or quotes around the key

### Dataset Download Issues
- Check your internet connection
- Verify the dataset name is correct in the code
- Try clearing the cache: `rm -rf .cache/` (or delete the cache folder)

### Memory Issues
- Reduce the dataset size by limiting the split (e.g., `split="train[:1000]"`)
- Reduce chunk size or retrieval count
- Close other applications to free up memory

### Import Errors
- Ensure all dependencies are installed: `pip install -r requirements.txt` (if available)
- Verify you're using the correct virtual environment
- Try reinstalling packages: `pip install --upgrade --force-reinstall <package>`

## Limitations

- Requires OpenAI API key and internet connection
- First run takes time to download and process data
- Dataset size affects memory usage
- API costs depend on usage (embeddings + LLM calls)

## Future Improvements

- [ ] Support for local LLMs (no API required)
- [ ] Multiple dataset options
- [ ] Export/import vector stores
- [ ] Conversation history
- [ ] Batch question processing
- [ ] Custom dataset upload

## License

This project is open source and available for educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues or questions, please open an issue on the repository.

---

**Note**: Make sure to keep your `.env` file secure and never commit it to version control!
