package ma.emsi.elboudihi.tp2elboudihiweb.llm;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;

import jakarta.enterprise.context.Dependent;

import java.io.Serializable;
import java.util.List;
import java.util.Map;

@Dependent
public class LlmClient implements Serializable {

    private String systemRole;
    private Assistant assistant;
    private ChatMemory chatMemory;

    public LlmClient() {

        String apiKey = System.getenv("GEMINI_KEY");

        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(apiKey)
                .modelName("gemini-3.5-flash-lite")
                .temperature(0.2)
                .logRequests(true)
                .logResponses(true)
                .build();

        this.chatMemory =
                MessageWindowChatMemory.withMaxMessages(20);

        // Modele d'embeddings

        EmbeddingModel embeddingModel =
                new AllMiniLmL6V2EmbeddingModel();

        // Recuperateur du PDF sur le RAG

        ContentRetriever ragRetriever =
                creerContentRetriever("rag.pdf", embeddingModel);

        // Recuperateur du PDF sur SQL

        ContentRetriever sqlRetriever =
                creerContentRetriever("sql.pdf", embeddingModel);

        // Description des deux sources

        Map<ContentRetriever, String> retrievers = Map.of(
                ragRetriever,
                "Support de cours sur l'intelligence artificielle, "
                        + "les LLM, le fine-tuning et le RAG.",

                sqlRetriever,
                "Support de cours sur les bases de donnees "
                        + "relationnelles et le langage SQL."
        );

        // Routage intelligent

        QueryRouter queryRouter =
                new LanguageModelQueryRouter(model, retrievers);

        RetrievalAugmentor retrievalAugmentor =
                DefaultRetrievalAugmentor.builder()
                        .queryTransformer(
                                CompressingQueryTransformer.builder()
                                        .chatModel(model)
                                        .build()
                        )
                        .queryRouter(queryRouter)
                        .build();

        // Creation de l'assistant

        this.assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();
    }

    private ContentRetriever creerContentRetriever(
            String fichier,
            EmbeddingModel embeddingModel) {

        DocumentParser parser =
                new ApacheTikaDocumentParser();

        Document document =
                ClassPathDocumentLoader.loadDocument(
                        fichier, parser
                );

        DocumentSplitter splitter =
                DocumentSplitters.recursive(300, 30);

        List<TextSegment> segments =
                splitter.split(document);

        List<Embedding> embeddings =
                embeddingModel.embedAll(segments).content();

        EmbeddingStore<TextSegment> embeddingStore =
                new InMemoryEmbeddingStore<>();

        embeddingStore.addAll(embeddings, segments);

        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    public void setSystemRole(String systemRole) {

        this.systemRole = systemRole;

        chatMemory.clear();
        chatMemory.add(SystemMessage.from(systemRole));
    }

    public String chat(String prompt) {

        return assistant.chat(prompt);
    }
}