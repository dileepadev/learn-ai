---
title: Introduction to Neo4j - Graph Databases for Connected Data and GraphRAG
description: Learn how Neo4j's property graph model and Cypher query language represent relationships, and how graphs and vector indexes support knowledge graph and GraphRAG applications.
---

Neo4j is a graph database that stores data as **nodes** (entities) and **relationships** (connections between them), each of which can hold properties. Relationships are stored as first-class elements, so traversing connections, such as "friends of friends" or "all suppliers of this component", does not require expensive joins the way it does in a relational database.

## The Property Graph Model

- **Nodes** have labels (`Person`, `Company`) and properties (`name`, `founded`).
- **Relationships** have a type and a direction (`WORKS_AT`, `SUPPLIES`) and can also have properties (`since`).

This maps naturally onto domains such as social networks, fraud rings, supply chains, recommendations, access control, and knowledge graphs extracted from text.

## Cypher

Cypher is Neo4j's declarative query language, which describes patterns in ASCII-art style.

```cypher
CREATE (a:Person {name: 'Ada'})-[:WORKS_AT {since: 2021}]->(c:Company {name: 'Acme'});

MATCH (p:Person)-[:WORKS_AT]->(c:Company {name: 'Acme'})
RETURN p.name AS employee;

// two-hop traversal: colleagues of Ada
MATCH (:Person {name: 'Ada'})-[:WORKS_AT]->(:Company)<-[:WORKS_AT]-(colleague:Person)
RETURN DISTINCT colleague.name;
```

From Python, the official driver runs the same queries:

```python
from neo4j import GraphDatabase

driver = GraphDatabase.driver("neo4j://localhost:7687", auth=("neo4j", "password"))
records, summary, keys = driver.execute_query(
    "MATCH (p:Person)-[:WORKS_AT]->(:Company {name: $company}) RETURN p.name AS name",
    company="Acme",
)
```

Always pass values as parameters (`$company`) instead of concatenating strings, which prevents injection and allows query plan caching.

## Role in AI Applications

- **GraphRAG**: build a knowledge graph from documents by extracting entities and relations with an LLM, then answer questions by traversing it for multi-hop reasoning that plain vector search handles poorly. See [GraphRAG](../generative-ai/graph-rag).
- **Hybrid retrieval**: Neo4j supports vector indexes on node properties, so you can find semantically similar nodes and then expand along relationships to gather context.
- **Agent memory**: store entities and relationships an agent learns over time.
- **Graph algorithms and ML**: centrality, community detection, and node embeddings feed features to downstream models.

## Cautions

Modeling matters: a graph helps when relationships are central to your queries, and offers little over a relational or document store when they are not. LLM-generated Cypher can be wrong or unsafe, so run it under a read-only role, validate it, and limit what it can touch. For vector-first needs see [pgvector](introduction-to-pgvector) or [Qdrant](introduction-to-qdrant), and for the general landscape, [vector databases](vector-databases-introduction).
