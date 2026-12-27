// Call the exact same experiment without writing a full bridge or solutions.
#define METALCLOVER_IN_MEMORY_TEST
#include "../m5-pro-amg-direct/direct.mm"
#include <CommonCrypto/CommonDigest.h>

extern "C" int run860(const void *links, const char *prefix, const char *shader,
                      int t0, int t1, void **outputs, const double *params) {
  @autoreleasepool {
    try {
      std::fill_n(outputs, 6, nullptr);
      const int times[2] = {t0, t1};
      auto sums = table(std::string(prefix) + ".hashes.csv",
                        "call,rhs,solution_sha256");
      const bool balanced = std::getenv("METALCLOVER_860_BALANCED") != nullptr;
      std::string first[6];
      auto collect = [&](unsigned call, unsigned mode, unsigned r,
                         MappedField &v) {
        if (mode >= 3 || r >= 2 || v.bytes != size_t(32) * 32 * 32 * 256 * 192)
          throw std::runtime_error("unexpected output");
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(v.data, CC_LONG(v.bytes), hash);
        sums << call << ',' << r << ',' << std::hex << std::setfill('0');
        for (unsigned char c : hash)
          sums << std::setw(2) << unsigned(c);
        sums << std::dec << std::endl;
        // Hold only the last copy of each physical solution for Chroma.
        // The first three timings then need no retained solution storage.
        auto &initial = first[2 * mode + r];
        std::string key(reinterpret_cast<char *>(hash), sizeof(hash));
        if (initial.empty())
          initial = key;
        if (initial != key)
          throw std::runtime_error("repeated solution changed");
        void *&saved = outputs[2 * mode + r];
        if (balanced ? (call <= 10) : (t0 >= 0 && (call <= 3 || call == 6)))
          return;
        if (saved) {
          if (std::memcmp(saved, v.data, v.bytes))
            throw std::runtime_error("repeated solution changed");
          return;
        }
        // Only the selected sink time slices go to the projection script.
        // Return ownership of the full anonymous mapping to native Chroma.
        if (t0 >= 0) {
          std::ifstream needed(std::string(prefix) + ".sinks" +
                               std::to_string(r));
          std::string name = std::string(prefix) + "-m" + std::to_string(mode) +
                             ".metal-mg.rhs" + std::to_string(r) + ".bin";
          std::ofstream out(name, std::ios::binary);
          out.exceptions(std::ios::failbit | std::ios::badbit);
          out.seekp(v.bytes - 1);
          out.put(0);
          int t, count = 0;
          size_t slice = v.bytes / 256;
          while (needed >> t) {
            if (t < 0 || t >= 256)
              throw std::runtime_error("invalid sink");
            out.seekp(t * slice);
            out.write(static_cast<const char *>(v.data) + t * slice, slice);
            ++count;
          }
          out.close();
          if (!count || !needed.eof())
            throw std::runtime_error("missing sink");
        }
        saved = v.data;
        v.data = nullptr;
      };
      run("", prefix, [NSString stringWithUTF8String:shader], times, links,
          params, collect, balanced);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL " << e.what() << std::endl;
      return 1;
    }
  }
}
