import type { APIRoute } from "astro";
import { getCollection } from "astro:content";
import { categoryOf, docHref, labelFor } from "../utils/categories";

/** Loaded by the search box on first use, so pages do not carry the full article list. */
export const GET: APIRoute = async () => {
  const docs = await getCollection("docs");

  return Response.json(
    docs.map((doc) => ({
      title: doc.data.title,
      description: doc.data.description ?? "",
      section: labelFor(categoryOf(doc.id)),
      href: docHref(doc.id),
    })),
  );
};
