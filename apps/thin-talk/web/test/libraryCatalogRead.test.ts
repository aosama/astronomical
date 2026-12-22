import assert from "node:assert/strict";
import { test } from "node:test";
import type { DaemonClient } from "../src/daemon/DaemonClient";
import { sharedLibraryCatalogRead } from "../src/daemon/LibraryCatalogRead";

/** A client that counts its catalog reads and answers each with `catalogAnswer`. */
function countingClient(catalogAnswer: string | Error): { client: DaemonClient; catalogReadCount: () => number } {
  let catalogReadCount = 0;
  const client = {
    fetchLibraryCatalogText: async () => {
      catalogReadCount += 1;
      if (catalogAnswer instanceof Error) {
        throw catalogAnswer;
      }
      return catalogAnswer;
    },
  } as unknown as DaemonClient;
  return { client, catalogReadCount: () => catalogReadCount };
}

test("should_read_the_catalog_once_for_every_reader", async () => {
  const { client, catalogReadCount } = countingClient('{"entries":[]}');
  const catalogRead = sharedLibraryCatalogRead(client);

  const catalogTexts = await Promise.all([catalogRead(), catalogRead(), catalogRead()]);

  assert.equal(catalogReadCount(), 1);
  assert.deepEqual(catalogTexts, ['{"entries":[]}', '{"entries":[]}', '{"entries":[]}']);
});

test("should_give_a_reader_that_asks_after_the_read_finished_the_same_text", async () => {
  const { client, catalogReadCount } = countingClient('{"entries":[]}');
  const catalogRead = sharedLibraryCatalogRead(client);
  await catalogRead();

  assert.equal(await catalogRead(), '{"entries":[]}');
  assert.equal(catalogReadCount(), 1);
});

test("should_fail_every_reader_when_the_one_read_fails", async () => {
  const { client, catalogReadCount } = countingClient(new Error("engine busy"));
  const catalogRead = sharedLibraryCatalogRead(client);

  await assert.rejects(catalogRead(), /engine busy/);
  await assert.rejects(catalogRead(), /engine busy/);
  assert.equal(catalogReadCount(), 1, "a failed read is not retried within one refresh");
});

test("should_not_read_the_catalog_until_a_reader_asks", () => {
  const { client, catalogReadCount } = countingClient('{"entries":[]}');
  sharedLibraryCatalogRead(client);
  assert.equal(catalogReadCount(), 0);
});
