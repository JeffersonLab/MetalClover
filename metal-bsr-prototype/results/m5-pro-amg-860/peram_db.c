// Read-only FileDB helper. Metadata is XML. For requested keys return only
// the two dimensions and the first complex double of each Chroma matrix.
#include <ffdb_db.h>
#include <stdio.h>
#include <stdlib.h>

static int read_records(FFDB_DB *db) {
  unsigned char key[25]; // four network-order ints and "U-0.0860\n"
  FFDB_DBT k = {key, sizeof key};
  while (1) {
    size_t n = fread(key, 1, sizeof key, stdin);
    if (!n && feof(stdin))
      return 0;
    FFDB_DBT value = {0};
    if (n != sizeof key || db->get(db, &k, &value, 0)) {
      fprintf(stderr, "Missing or invalid perambulator key\n");
      return 1;
    }
    int ok = value.size == 8 + 384 * 384 * 16 &&
             fwrite(value.data, 1, 24, stdout) == 24;
    free(value.data);
    if (!ok) {
      fprintf(stderr, "Wrong matrix size or write error\n");
      return 1;
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3)
    return 2;
  FFDB_DB *db = ffdb_dbopen(argv[1], O_RDONLY, 0, NULL);
  if (!db) {
    perror(argv[1]);
    return 1;
  }
  int rc;
  if (argc == 2) {
    unsigned int n = ffdb_max_user_info_len(db);
    unsigned char *data = malloc(n);
    rc = !data || ffdb_get_user_info(db, data, &n) != 0 ||
         fwrite(data, 1, n, stdout) != n;
    free(data);
  } else {
    rc = read_records(db);
  }
  return db->close(db) != 0 || rc || fflush(stdout) != 0;
}
