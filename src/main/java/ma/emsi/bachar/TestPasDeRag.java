package ma.emsi.bachar;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.List;
import java.util.Map;
import java.util.Scanner;

public class TestPasDeRag {

    public static void main(String[] args) {
        EmbeddingModel modele = new AllMiniLmL6V2EmbeddingModel();
        EmbeddingStore<TextSegment> magasinRag = chargerDocument("rag.pdf", modele);
        ContentRetriever retrieverRag = creerRetriever(magasinRag, modele);
        ChatModel model = GoogleGenAiChatModel.builder()
                .apiKey(System.getenv("GEMINI_KEY"))
                .modelName("gemini-3.5-flash-lite")
                .logRequests(true)
                .logResponses(true)
                .build();
        PromptTemplate template = PromptTemplate.from(
                "Est-ce que la requête « {{question}} » porte sur l’IA ? " +
                        "Réponds seulement par oui, non ou peut-être, sans ponctuation."
        );

        QueryRouter routeur = new QueryRouter() {
            @Override
            public List<ContentRetriever> route(Query query) {
                String prompt = template.apply(Map.of("question", query.text())).text();
                String reponse = model.chat(prompt).trim();

                if ("non".equalsIgnoreCase(reponse)) {
                    return List.of();
                }
                return List.of(retrieverRag);
            }
        };
        DefaultRetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(routeur)
                .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();
        Scanner scanner = new Scanner(System.in);

        while (true) {
            System.out.print("Ta question (Entrée pour quitter) : ");
            String question = scanner.nextLine();
            if (question.isBlank()) {
                break;
            }
            System.out.println(assistant.chat(question));
        }
    }

    private static EmbeddingStore<TextSegment> chargerDocument(String fichier, EmbeddingModel modele) {
        Document document = ClassPathDocumentLoader.loadDocument(fichier, new ApacheTikaDocumentParser());
        List<TextSegment> segments = DocumentSplitters.recursive(1000, 100).split(document);

        EmbeddingStore<TextSegment> magasin = new InMemoryEmbeddingStore<>();
        magasin.addAll(modele.embedAll(segments).content(), segments);
        return magasin;
    }
    private static ContentRetriever creerRetriever(EmbeddingStore<TextSegment> magasin,
                                                   EmbeddingModel modele) {
        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(magasin)
                .embeddingModel(modele)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }
}