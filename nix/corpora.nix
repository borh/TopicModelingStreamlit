{ pkgs }:
let
  fetch =
    name: hash:
    pkgs.fetchzip {
      url = "https://nlp.lang.osaka-u.ac.jp/dh/b/materials/${name}.zip";
      inherit name hash;
    };
in
{
  "Aozora-Bunko-Fiction-Selection-2022-05-30" =
    fetch "Aozora-Bunko-Fiction-Selection-2022-05-30" "sha256-SojndEQcactQLWAcCAxIWXkpKluUAgydjq/Ixxpq4aY=";
  "soranoha-selection" =
    fetch "soranoha-selection" "sha256-rTQ3lj46TYFy2Dtwa1vzddzYNjNS1aZ90OKEbFMJlNQ=";
  "standard-ebooks-selection" =
    fetch "standard-ebooks-selection" "sha256-ZV94DA0xKJnjDv4On0NXSWQO5Dg8ngMGH9W+srz2j0U=";
}
